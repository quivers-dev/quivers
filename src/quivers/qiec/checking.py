"""Validation and type/effect inference for the QIEC reference kernel."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Generator, Mapping
from contextvars import ContextVar
from functools import cached_property
from typing import cast


import didactic.api as dx

from quivers._family_schemas import (
    _select_parameterization,
    _semantic_parameterizations,
)
from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec._pure_application import (
    _address_inert,
    _product_application,
    _pure_type,
    _record_layouts,
)

from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.effects import (
    ResumptionGrade,
    ResumptionInterval,
    ComputationType,
    EMPTY_ROW,
    EffectDef,
    EffectRequest,
    EffectRow,
    HandlerDef,
    OperationDef,
    RowEntry,
    elaborated_row,
    restore_tunneled,
    tunneled_instance,
)
from quivers.qiec.coverage import (
    BranchPattern,
    CoverageStatus,
    Reachability,
    check_indexed_coverage,
    constructor_skolems,
    equal_under,
    given_equations,
    join_branch_rows,
    refine_branch,
    solve_equations,
)
from quivers.qiec.erasure import Erasure, FiniteLayout
from quivers.qiec.evidence import BranchGiven, EqualityEvidence, Reflexivity
from quivers.qiec.invariants import InternalInvariantError
from quivers.qiec.index_sort_types import finite_index_sort, index_sort_type
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    EffectId,
    EffectInstanceId,
    EqualityId,
    FamilyId,
    HandlerId,
    OperationId,
    StaticScopeId,
    StaticVariableId,
    TypeId,
    _CLAUSE_SCOPE,
)
from quivers.qiec.substitution import (
    StaticSubstitution,
    match_function_rows,
    substitute_predicate,
    instantiate_operation,
    instantiate_telescope,
    substitute_effect,
    substitute_row,
    substitute_static,
    substitute_type,
)
from quivers.qiec.kinds import (
    DATA_ROW,
    NAT,
    TYPE,
    ContextSort,
    EffectBinder,
    IndexBinder,
    IndexSort,
    Kind,
    IntSort,
    NatSort,
    TextSort,
    ShapeSort,
    Telescope,
    TypeBinder,
    UserIndexSort,
)
from quivers.qiec.rows import (
    EMPTY_ROW_THEORY,
    RowCombination,
    RowContainment,
    RowOptional,
    RowPredicate,
    RowTheory,
    entails,
    render_predicate,
    render_type_row,
)
from quivers.qiec.terms import (
    Apply,
    ApplyPure,
    FromOrdinal,
    Ordinal,
    StaticElement,
    FieldProjection,
    HoleValue,
    Lambda,
    LetRec,
    IndexFold,
    IndexScan,
    Loop,
    Traverse,
    RecordConcat,
    RecordDefaults,
    RecordRestriction,
    RecordValue,
    SumCase,
    SumInjection,
    VariantCase,
    VariantEmbed,
    VariantInjection,
    VariantSplit,
    CallAddress,
    HandlerClauseAddress,
    HandlerReturnAddress,
    InstanceAddress,
    WithTraceAddresses,
    _CALL_ADDRESS,
    _INSTANCE_ADDRESS,
    _RETURN_ADDRESS,
    Resume,
    Mask,
    NewInstance,
    Call,
    AttachmentRef,
    Bind,
    Case,
    Computation,
    ConstructorValue,
    DistributionValue,
    BijectorValue,
    EvidenceValue,
    Handle,
    If,
    LiteralValue,
    Local,
    LogDensity,
    LogMass,
    ConditionalValue,
    Perform,
    PrimitiveApplication,
    Projection,
    Return,
    ParameterName,
    SiteValue,
    PlateShape,
    Gather,
    WeightSum,
    SegmentSum,
    KernelMatrix,
    DirectedTreeLogPartition,
    DppLogProb,
    AffineMap,
    TableMap,
    Reduction,
    Rowwise,
    TensorKernel,
    Comprehension,
    LetValue,
    TransportValue,
    TensorValue,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec._regular_families import RegularFamilies
from quivers.qiec.axes import (
    FiniteAxisError,
    axis_size,
    check_axes,
    constructor_field_types,
    dimension_size,
    permuted_axes_note,
)
from quivers.qiec.canonical import (
    LOG_WEIGHT,
    SITE_CONSTRUCTOR,
    sampleable_type,
    sampled_element,
    tensor_shape,
    tensor_type,
)
from quivers.qiec.bijectors import (
    BijectorEntry,
    bijection_chain,
    bijection_shapes,
    bijector_entry,
)
from quivers.qiec.families import (
    FAMILIES,
    DistributionFamily,
    FamilyParameter,
    constraint_element,
)
from quivers.qiec.family_shapes import (
    match_family_shapes,
    open_binders_text,
    undetermined_binders,
)
from quivers.qiec.kernel_application import kernel_result_type
from quivers.qiec.numbers import _holds_structured_values
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.tensor_kernels import KernelTypeError
from quivers.qiec.phrases import (
    Mention,
    Phrase,
    mention_name,
    mention_row,
    mention_entry,
    mention_rows,
    mention_static,
    phrase,
)
from quivers.qiec.types import (
    IndexTerm,
    RowField,
    is_type,
    sum_summands,
    BOOL,
    COMPLEX,
    product_type,
    INT,
    REAL,
    STRING,
    UNIT,
    EffectRef,
    EffectVariable,
    EqualityType,
    FunctionType,
    IndexConstructor,
    IndexInstantiation,
    IndexProduct,
    IndexSum,
    IndexLiteral,
    IndexVariable,
    AbstractAxisExtent,
    AxisExtent,
    RecordType,
    ShapeIndex,
    StaticArgument,
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
    fin_extent,
    fin_type,
    guaranteed_size,
    index_sort,
    multiply_indices,
    render_static,
    static_kind,
    validate_static_argument,
)


type HoleObserver = Callable[[HoleValue, CheckContext], None]
"""Receives each typed hole the checker meets, with the context it is in."""

HOLE_OBSERVER: ContextVar[HoleObserver | None] = ContextVar(
    "HOLE_OBSERVER", default=None
)
"""The observer of typed holes for checks in the current context, if any.

A hole checks at its type without consulting the observer; the observer
only learns where each hole is and what is in scope there, which is how
[`hole_goals`][quivers.qiec.goals.hole_goals] reports goals.
"""


class KernelError(TypeError):
    """A static QIEC kernel rejection.

    Carries a stable diagnostic code alongside its message. The code is
    attached where the rejection is raised, because only that site knows
    which condition fired; classifying by message text afterwards is a
    guess that silently changes whenever the prose is reworded.

    Parameters
    ----------
    message : str | Phrase
        What was rejected, in prose, for a human reader: text, or a phrase
        that keeps the names and types it mentions so that the reporter
        writes them as its user spells them.
    code : str
        The member of the published code set that names the condition.
    expected : TypeExpr or None
        For a rejected type, the type the position requires; None for any
        other rejection.
    actual : TypeExpr or None
        For a rejected type, the type the position was given; None for
        any other rejection.
    operand : TypeExpr or None
        For a rejected operand, at a position that needs its values or
        operations known, its type; None for any other rejection.
    argument : tuple[ComputationId, int] or None
        For a rejected argument of a call, the computation called and the
        argument's position, counted from zero; None for any other
        rejection. The kernel knows a parameter by its position alone, so
        the reporter names it as the declaration does.
    """

    def __init__(
        self,
        message: str | Phrase,
        code: str,
        *,
        expected: TypeExpr | None = None,
        actual: TypeExpr | None = None,
        operand: TypeExpr | None = None,
        argument: tuple[ComputationId, int] | None = None,
    ) -> None:
        self.phrase = message if isinstance(message, Phrase) else None
        self.message = message if isinstance(message, str) else message.render()
        super().__init__(self.message)
        self.code = code
        self.expected = expected
        self.actual = actual
        self.operand = operand
        self.argument = argument


def type_mismatch(
    message: str | Phrase,
    code: str,
    *,
    expected: TypeExpr,
    actual: TypeExpr,
    argument: tuple[ComputationId, int] | None = None,
) -> KernelError:
    """The rejection of a value whose type is not the one its position takes.

    Parameters
    ----------
    message : str | Phrase
        What was rejected, in prose, for a human reader.
    code : str
        A member of the published code set.
    expected : TypeExpr
        The type the position requires.
    actual : TypeExpr
        The type the position was given.
    argument : tuple[ComputationId, int] or None
        The computation called and the argument's position, when the value
        is an argument of a call.

    Returns
    -------
    KernelError
        The rejection, carrying both types.
    """
    return KernelError(
        message, code, expected=expected, actual=actual, argument=argument
    )


class StaticScope(QiecModel):
    """The three disjoint namespaces visible in a declaration body.

    Parameters
    ----------
    types
        Type binders in scope, each with its kind.
    indices
        Index binders in scope, each with its sort.
    effects
        Effect binder names in scope.
    """

    types: tuple[tuple[str, Kind], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    indices: tuple[tuple[str, IndexSort], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    effects: tuple[str, ...] = ()

    @property
    def names(self) -> frozenset[str]:
        """Every static name bound here, across all three namespaces.

        Returns
        -------
        frozenset[str]
            The union of the type, index, and effect binder names. The
            namespaces are disjoint by construction, so this is what
            shadowing is tested against.
        """
        return frozenset(
            (
                *[name for name, _ in self.types],
                *[name for name, _ in self.indices],
                *self.effects,
            )
        )

    def extend(self, telescope: Telescope, *, subject: str) -> StaticScope:
        """Return this scope widened by a telescope's binders.

        Parameters
        ----------
        telescope : Telescope
            Binders to add. Each must be a type, index, or effect binder.
        subject : str
            What is being extended, named in any diagnostic so the error
            points at the declaration rather than at the scope.

        Returns
        -------
        StaticScope
            A scope carrying the original binders and the new ones.

        Raises
        ------
        KernelError
            If a binder is of an unknown class, or if its name is already
            bound. Shadowing is rejected rather than resolved so a static
            name always denotes one thing within a declaration.
        """
        types = list(self.types)
        indices = list(self.indices)
        effects = list(self.effects)
        seen = set(self.names)
        for binder in telescope:
            name = getattr(binder, "name", None)
            if not isinstance(name, str):  # pragma: no cover - closed binder union
                raise InternalInvariantError(f"unknown binder in {subject}: {binder!r}")
            if name in seen:
                raise KernelError(
                    f"static binder {name!r} is shadowed in {subject}", "qiec-duplicate"
                )
            seen.add(name)
            if isinstance(binder, TypeBinder):
                types.append((binder.name, binder.kind))
            elif isinstance(binder, IndexBinder):
                indices.append((binder.name, binder.sort))
            elif isinstance(binder, EffectBinder):
                effects.append(binder.name)
            else:  # pragma: no cover - closed binder union
                raise InternalInvariantError(f"unknown binder in {subject}: {binder!r}")
        return StaticScope(
            types=tuple(types), indices=tuple(indices), effects=tuple(effects)
        )

    def type_kind(self, name: str) -> Kind | None:
        """The kind of a type binder in scope.

        Parameters
        ----------
        name : str
            The binder name to resolve.

        Returns
        -------
        Kind or None
            The binder's kind, or None when `name` is not a type binder
            here. None does not mean unbound: the name may be an index or
            effect binder instead.
        """
        return next((kind for candidate, kind in self.types if candidate == name), None)

    def index_sort(self, name: str) -> IndexSort | None:
        """The sort of an index binder in scope.

        Parameters
        ----------
        name : str
            The binder name to resolve.

        Returns
        -------
        IndexSort or None
            The binder's sort, or None when `name` is not an index binder
            here.
        """
        return next(
            (sort for candidate, sort in self.indices if candidate == name), None
        )


class ComputationSignature(QiecModel):
    """What a call needs to know about a computation it invokes.

    A signature rather than a declaration, and deliberately so: a call
    resolves against this, not against the callee's body. That is what
    lets every signature be collected before any body is checked, which
    in turn makes a forward call and mutual recursion ordinary rather
    than requiring a forward declaration.

    Parameters
    ----------
    id : ComputationId
        The declaration's stable identity, which the call carries.
    name : str
        The authored name, used in diagnostics.
    telescope : Telescope
        Static binders the computation takes.
    parameters : tuple[TypeExpr, ...]
        Value parameter types, in order, before instantiation.
    result : TypeExpr
        The result type before instantiation.
    effects : EffectRow
        The row the computation performs, before instantiation.
    """

    id: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    telescope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: tuple[TypeExpr, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    effects: EffectRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    predicates: tuple[RowPredicate, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    """The row predicates the computation assumes, over its row binders.

    A call must entail each predicate at its static arguments.
    """


class _DistributionContracts(Mapping[str, DistributionFamily]):
    """Lookup a small immutable extension without copying the builtin catalog.

    Parameters
    ----------
    definitions : tuple[DistributionFamily, ...]
        Checked compilation-local contracts.
    """

    def __init__(self, definitions: tuple[DistributionFamily, ...]) -> None:
        self.definitions = definitions

    def __getitem__(self, name: str) -> DistributionFamily:
        """Look up a contract.

        Parameters
        ----------
        name : str
            Family name.

        Returns
        -------
        DistributionFamily
            Custom or builtin contract.
        """
        for item in self.definitions:
            if item.name == name:
                return item
        return FAMILIES[name]

    def __iter__(self):
        """Iterate over known family names.

        Returns
        -------
        Iterator[str]
            Builtin and compilation-local names.
        """
        return iter((*FAMILIES, *(item.name for item in self.definitions)))

    def __len__(self) -> int:
        """Count known family names.

        Returns
        -------
        int
            Total number of contracts.
        """
        return len(FAMILIES) + len(self.definitions)


class KernelRegistry(QiecModel):
    """Resolved declarations used by the reference checker.

    Every table is keyed by stable identity, so a lookup never depends on a
    display name.

    Parameters
    ----------
    distribution_families
        Compilation-local distribution contracts, extending the builtin table.
    bijectors
        The bijectors the module declares, by name, which a bijection's
        name resolves to before the registered bijectors.
    families
        Indexed data families by identity.
    constructors
        Family constructors by identity.
    effects
        Effect interfaces by identity.
    operations
        Each operation by identity, paired with the interface declaring it.
    handlers
        Handler declarations by identity.
    type_constructors
        Type constructors by identity, recording the telescope each is
        known with.
    computations
        Named computation signatures by identity.
    computation_bodies
        The resolved local definitions available for checked pure application.
    instance_names
        The source name of each lexical effect instance, for rendering
        rows in diagnostics.
    elaborated
        The instances whose higher-order requests elaboration replaces,
        each with the row its elaborator introduces: a request to one
        performs that row, which is what the request becomes.
    layout
        The layout the module records it was erased by
        (`erased_layout`), or None for a module that is not erased. The
        terms of an erased module are checked in the erased type system: a
        kernel's claimed result type is compared with the erasure, by this
        layout, of the type its rule derives. Read off the module when its
        registry is built, which checks the record.
    """

    distribution_families: tuple[DistributionFamily, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    bijectors: Mapping[str, BijectorEntry] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    families: dict[FamilyId, FamilyDecl] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    constructors: dict[ConstructorId, ConstructorDecl] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    effects: dict[EffectId, EffectDef] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    operations: dict[OperationId, tuple[EffectDef, OperationDef]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    handlers: dict[HandlerId, HandlerDef] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    type_constructors: dict[TypeId, TypeConstructorRef] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    computations: dict[ComputationId, ComputationSignature] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    computation_bodies: dict[ComputationId, Computation] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    instance_names: dict[EffectInstanceId, str] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    elaborated: dict[EffectInstanceId, EffectRow] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    layout: FiniteLayout | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @property
    def axis_erased(self) -> bool:
        """Whether the module is checked in the erased type system.

        Returns
        -------
        bool
            True when the module has a `layout`.
        """
        return self.layout is not None

    @cached_property
    def _pure_records(self) -> dict[TypeConstructorRef, ConstructorDecl]:
        """Index the registered singleton record layouts once.

        Returns
        -------
        mapping
            The exact nominal types admitted for pure application.
        """
        return _record_layouts(self.families.values(), self.constructors)

    @cached_property
    def _families_by_type(self) -> dict[TypeId, FamilyDecl]:
        """Index the registered families by the identity of their type constructor.

        `register_family` keeps the index current as families are added.

        Returns
        -------
        dict of TypeId to FamilyDecl
            Each registered family under its type constructor's identity.
        """
        return {family.type_constructor.id: family for family in self.families.values()}

    def family_by_type_id(self, type_id: TypeId) -> FamilyDecl | None:
        """The registered family whose type constructor has an identity.

        Parameters
        ----------
        type_id : TypeId
            A type constructor's identity.

        Returns
        -------
        FamilyDecl or None
            The family introducing that constructor, or ``None`` when no
            registered family does (a built-in type constructor, say).
        """
        return self._families_by_type.get(type_id)

    @cached_property
    def _inert_bodies(self) -> dict[ComputationId, Computation]:
        """Remember proofs for the actual immutable bodies checked here.

        Returns
        -------
        dict of ComputationId to Computation
            The address-inert bodies already checked by this registry.
        """
        return {}

    @property
    def distributions(self) -> Mapping[str, DistributionFamily]:
        """Builtin and explicitly retained custom distribution contracts.

        Returns
        -------
        Mapping[str, DistributionFamily]
            Read-only contract lookup for this checking context.
        """
        if not self.distribution_families:
            return FAMILIES
        return _DistributionContracts(self.distribution_families)

    def _record_type_constructor(self, constructor: TypeConstructorRef) -> None:
        """Remember one type constructor's telescope, or confirm it.

        Parameters
        ----------
        constructor : TypeConstructorRef
            The constructor whose telescope metadata to record. A
            constructor already recorded is checked for agreement rather
            than overwritten.

        Raises
        ------
        KernelError
            If the constructor is already known with a different
            telescope, which would make one identity mean two arities.
        """
        existing = self.type_constructors.get(constructor.id)
        if existing is not None and existing.telescope != constructor.telescope:
            raise KernelError(
                f"conflicting telescope metadata for type constructor {constructor.id}",
                "qiec-malformed",
            )
        if existing is None:
            self.type_constructors[constructor.id] = constructor

    def _record_type_constructors(self, term: StaticArgument) -> None:
        """Record every type constructor reachable from a static term.

        Parameters
        ----------
        term : StaticArgument
            The term to walk. Structures that carry no constructor are
            ignored rather than rejected, since this collects metadata
            and does not validate.

        Raises
        ------
        KernelError
            If a constructor found here disagrees with one already
            recorded under the same identity.
        """
        if isinstance(term, TypeApplication):
            self._record_type_constructor(term.constructor)
            for argument in term.arguments:
                self._record_type_constructors(argument)
            return
        if isinstance(term, FunctionType):
            self._record_type_constructors(term.parameter)
            self._record_type_constructors(term.result)
            for entry in term.effects.entries:
                self._record_type_constructors(entry.effect)
            return
        if isinstance(term, RecordType | VariantType):
            self._record_type_constructors(term.row)
            return
        if isinstance(term, TypeRow):
            for field in term.fields:
                self._record_type_constructors(field.type)
            return
        if isinstance(term, EqualityType):
            self._record_type_constructors(term.left)
            self._record_type_constructors(term.right)
            return
        if isinstance(term, IndexSum | IndexProduct):
            for argument in _size_parts(term):
                self._record_type_constructors(argument)
            return
        if isinstance(term, EffectRef | IndexConstructor):
            for argument in term.arguments:
                self._record_type_constructors(argument)
            return
        if isinstance(term, IndexInstantiation):
            for part in (term.body, *term.values):
                self._record_type_constructors(part)
            return
        if isinstance(term, ShapeIndex):
            for dimension in term.dimensions:
                self._record_type_constructors(dimension)

    def _validate_effect_references(
        self,
        term: StaticArgument,
        additional: tuple[EffectDef, ...] = (),
    ) -> None:
        """Check every interface application reachable from a static term.

        Parameters
        ----------
        term : StaticArgument
            The term to walk.
        additional : tuple[EffectDef, ...]
            Declarations not yet in the registry to consider alongside it.
            This is what lets a declaration's own signature mention the
            interface being declared. An application naming a declaration
            found in neither is left alone rather than rejected, since an
            unregistered interface is resolved elsewhere.

        Raises
        ------
        KernelError
            If an application names a known declaration but does not
            saturate its telescope, or supplies an ill-kinded argument.
        """
        if isinstance(term, EffectRef):
            for argument in term.arguments:
                self._validate_effect_references(argument, additional)
            definition = self.effects.get(term.id) or next(
                (candidate for candidate in additional if candidate.ref.id == term.id),
                None,
            )
            if definition is not None and not definition.matches(term):
                raise KernelError(
                    f"invalid application of effect interface {term.name!r}",
                    "qiec-kind",
                )
            return
        if isinstance(term, IndexSum | IndexProduct):
            for argument in _size_parts(term):
                self._validate_effect_references(argument, additional)
            return
        if isinstance(term, TypeApplication | IndexConstructor):
            for argument in term.arguments:
                self._validate_effect_references(argument, additional)
            return
        if isinstance(term, IndexInstantiation):
            for part in (term.body, *term.values):
                self._validate_effect_references(part, additional)
            return
        if isinstance(term, FunctionType):
            self._validate_effect_references(term.parameter, additional)
            self._validate_effect_references(term.result, additional)
            for entry in term.effects.entries:
                self._validate_effect_references(entry.effect, additional)
            return
        if isinstance(term, RecordType | VariantType):
            self._validate_effect_references(term.row, additional)
            return
        if isinstance(term, TypeRow):
            for field in term.fields:
                self._validate_effect_references(field.type, additional)
            return
        if isinstance(term, EqualityType):
            self._validate_effect_references(term.left, additional)
            self._validate_effect_references(term.right, additional)
            return
        if isinstance(term, ShapeIndex):
            for dimension in term.dimensions:
                self._validate_effect_references(dimension, additional)

    def validate_static(
        self,
        term: StaticArgument,
        scope: StaticScope | None = None,
    ) -> None:
        """Validate a static term against every declaration known here.

        Parameters
        ----------
        term : StaticArgument
            The static term to check.
        scope : StaticScope or None
            Binders in scope at the term's position. None means the empty
            scope, so any variable reference is out of scope.

        Raises
        ------
        KernelError
            If the term is ill-kinded, references an unbound static
            variable, or applies a known declaration wrongly.
        """
        check_static(term, scope, registry=self)
        self._record_type_constructors(term)

    def validate_type(
        self,
        type_: TypeExpr,
        scope: StaticScope | None = None,
    ) -> None:
        """Validate a value type against every declaration known here.

        Parameters
        ----------
        type_ : TypeExpr
            The value type to check.
        scope : StaticScope or None
            Binders in scope at the type's position. None means the empty
            scope.

        Raises
        ------
        KernelError
            If the type is ill-kinded or references an unbound variable.
        """
        check_type(type_, scope, registry=self)
        self._record_type_constructors(type_)
        try:
            check_axes(type_, self)
        except FiniteAxisError as error:
            raise KernelError(
                error.message if error.phrase is None else error.phrase,
                error.code,
            ) from error

    def validate_effect_row(self, row: EffectRow) -> None:
        """Validate all concrete interface applications in an effect row.

        Parameters
        ----------
        row : EffectRow
            The row whose entries to check. An open tail carries no
            application and so is not checked here.

        Raises
        ------
        KernelError
            If an entry applies its interface wrongly.
        """
        for entry in row.entries:
            self.validate_static(entry.effect)

    def validate_computation_type(self, type_: ComputationType) -> None:
        """Validate both strata of a computation type.

        Parameters
        ----------
        type_ : ComputationType
            The computation type whose effect row and result type to
            check.

        Raises
        ------
        KernelError
            If either stratum is ill-formed.
        """
        self.validate_effect_row(type_.effects)
        self.validate_type(type_.result)

    def register_family(self, family: FamilyDecl) -> None:
        """Record an indexed family declaration.

        Parameters
        ----------
        family : FamilyDecl
            The family to register, with its uniform parameters and its
            refinable indices.

        Raises
        ------
        KernelError
            If a family with this identity is already registered, if two
            of its binders share a name, or if its type constructor
            disagrees with one already recorded.
        """
        if family.id in self.families:
            raise KernelError(
                f"family already registered: {family.name!r}", "qiec-duplicate"
            )
        StaticScope().extend(
            (*family.parameters, *family.indices),
            subject=f"family {family.name!r}",
        )
        self._record_type_constructor(family.type_constructor)
        self.families[family.id] = family
        self._families_by_type[family.type_constructor.id] = family
        self._pure_records.update(_record_layouts((family,), self.constructors))

    def register_constructor(self, constructor: ConstructorDecl) -> None:
        """Record a constructor against the family that declares it.

        Parameters
        ----------
        constructor : ConstructorDecl
            The constructor to register. Its family must already be
            registered and must list this constructor.

        Raises
        ------
        KernelError
            If the constructor is already registered, if its family is
            unknown or does not declare it, if it returns the wrong
            number of result indices, if its telescope shadows a family
            binder, or if a field type or result index is ill-formed.
        """
        if constructor.id in self.constructors:
            raise KernelError(
                f"constructor already registered: {constructor.name!r}",
                "qiec-duplicate",
            )
        family = self.families.get(constructor.family)
        if family is None:
            raise KernelError(
                f"unknown family for constructor {constructor.name!r}", "qiec-unbound"
            )
        if constructor.id not in family.constructors:
            raise KernelError(
                f"constructor {constructor.name!r} is not declared by family {family.name!r}",
                "qiec-index",
            )
        if len(constructor.result_indices) != len(family.indices):
            raise KernelError(
                f"constructor {constructor.name!r} returns "
                f"{len(constructor.result_indices)} indices; expected {len(family.indices)}",
                "qiec-index",
            )
        family_names = {binder.name for binder in (*family.parameters, *family.indices)}
        constructor_names = {binder.name for binder in constructor.telescope}
        shadowed = family_names & constructor_names
        if shadowed:
            raise KernelError(
                f"constructor {constructor.name!r} shadows family binders: {shadowed!r}",
                "qiec-duplicate",
            )
        scope = (
            StaticScope()
            .extend(
                family.parameters,
                subject=f"family parameters of {family.name!r}",
            )
            .extend(
                constructor.telescope,
                subject=f"constructor {constructor.name!r}",
            )
        )
        for field_definition in constructor.fields:
            self.validate_type(field_definition.type, scope)
        for result, binder in zip(
            constructor.result_indices,
            family.indices,
            strict=True,
        ):
            self.validate_static(result, scope)
            _check_binder_argument(
                binder,
                result,
                subject=f"result index of constructor {constructor.name!r}",
            )
        self.constructors[constructor.id] = constructor
        self._pure_records.update(_record_layouts((family,), self.constructors))

    def register_effect(self, effect: EffectDef) -> None:
        """Record an effect interface and index its operations.

        Each operation's signature is checked in a scope carrying the
        interface binders and then its own, and may mention the interface
        being declared.

        Parameters
        ----------
        effect : EffectDef
            The interface to register.

        Raises
        ------
        KernelError
            If the interface or one of its operations is already
            registered, if a binder is shadowed, or if an argument or
            result type is ill-formed.
        """
        if effect.ref.id in self.effects:
            raise KernelError(
                f"effect already registered: {effect.ref.name!r}", "qiec-duplicate"
            )
        interface_scope = StaticScope().extend(
            effect.telescope,
            subject=f"effect {effect.ref.name!r}",
        )
        for operation in effect.operations:
            if operation.id in self.operations:
                raise KernelError(
                    f"operation already registered: {operation.name!r}",
                    "qiec-duplicate",
                )
            operation_scope = interface_scope.extend(
                operation.telescope,
                subject=f"operation {operation.name!r}",
            )
            for argument in operation.arguments:
                self.validate_type(argument.type, operation_scope)
                self._validate_effect_references(argument.type, (effect,))
            self.validate_type(operation.result_type, operation_scope)
            self._validate_effect_references(operation.result_type, (effect,))
        self.effects[effect.ref.id] = effect
        for operation in effect.operations:
            self.operations[operation.id] = (effect, operation)

    def register_handler(self, handler: HandlerDef) -> None:
        """Record a handler against the interface it handles.

        Coverage is checked here rather than at construction, because it
        is a claim about the interface's operations and only the registry
        knows those.

        Parameters
        ----------
        handler : HandlerDef
            The handler signature to register.

        Raises
        ------
        KernelError
            If the handler is already registered, if its telescope
            shadows a binder, if its input, output, parameter types, or
            introduced row is ill-formed, if the interface it names is unknown or wrongly
            applied, if a clause covers an operation the interface does
            not declare, or if the handler claims totality while leaving
            an operation uncovered, or if an authored clause body fails
            to check, answers the wrong type, or resumes more often than
            its grade allows.
        """
        if handler.id in self.handlers:
            raise KernelError(
                f"handler already registered: {handler.name!r}", "qiec-duplicate"
            )
        scope = StaticScope().extend(
            handler.telescope,
            subject=f"handler {handler.name!r}",
        )
        self.validate_static(handler.effect, scope)
        self.validate_type(handler.input_type, scope)
        self.validate_type(handler.output_type, scope)
        for parameter in handler.parameters:
            self.validate_type(parameter.type, scope)
        for entry in handler.introduced.entries:
            self.validate_static(entry.effect, scope)
            introduced = self.effects.get(entry.effect.id)
            if introduced is None or not introduced.matches(entry.effect):
                raise KernelError(
                    f"handler {handler.name!r} introduces an unknown effect interface",
                    "qiec-unbound",
                )
        effect = self.effects.get(handler.effect.id)
        if effect is None or not effect.matches(handler.effect):
            raise KernelError(
                f"unknown effect interface for handler {handler.name!r}", "qiec-unbound"
            )
        declared = {operation.id for operation in effect.operations}
        clauses = {clause.operation for clause in handler.clauses}
        unknown = clauses - declared
        if unknown:
            raise KernelError(
                f"handler has clauses for unknown operations: {unknown!r}",
                "qiec-handler",
            )
        if handler.total and clauses != declared:
            missing = declared - clauses
            raise KernelError(
                f"total handler is missing operations: {missing!r}", "qiec-handler"
            )
        self._check_handler_bodies(
            handler,
            effect,
            substitution=instantiate_telescope(
                effect.telescope, handler.effect.arguments
            ),
        )
        self.handlers[handler.id] = handler

    def _check_handler_bodies(
        self,
        handler: HandlerDef,
        effect: EffectDef,
        *,
        substitution: StaticSubstitution,
    ) -> None:
        """Type every authored clause body and hold it to its grade.

        A clause body answers the handler's output type, reads the
        handler's parameters, and inside it `resume` carries what the
        handled operation returns and a value for every parameter. These
        come from the declaration and the interface rather than from the
        clause, so they are established here rather than at the clause. A
        body performs at most the effects the handler introduces, since
        those are what the row of a handled computation gains.

        Parameters
        ----------
        handler : HandlerDef
            The handler being registered.
        effect : EffectDef
            The interface it handles, already matched against its
            application.
        substitution : StaticSubstitution
            The interface telescope instantiated at that application.

        Raises
        ------
        KernelError
            If a clause body fails to check, answers a type other than
            the handler's output, performs an effect the handler does not
            introduce, or resumes more often than its grade allows.
        """
        output = substitute_type(handler.output_type, substitution)
        parameters = CheckContext()
        for parameter in handler.parameters:
            parameters = parameters.extend(parameter)
        if handler.return_clause is not None:
            clause = handler.return_clause
            context = parameters.extend(clause.binder)
            actual = infer_computation(clause.body, self, context)
            self._check_introduced(
                handler, actual.effects, context, subject="return clause"
            )
            if not context.converts(actual.result, output):
                raise type_mismatch(
                    phrase(
                        f"return clause of handler {handler.name!r} answers ",
                        mention_static(actual.result),
                        ", not the declared ",
                        mention_static(output),
                    ),
                    "qiec-handler-body",
                    expected=output,
                    actual=actual.result,
                )
        for clause in handler.clauses:
            if clause.body is None:
                continue
            _, operation = self.operation(clause.operation)
            parameter_types, resumed = instantiate_operation(
                operation,
                tuple(_binder_variable(binder) for binder in operation.telescope),
                substitution,
            )
            if len(clause.parameters) != len(parameter_types):
                raise KernelError(
                    f"clause {operation.name!r} of handler {handler.name!r} "
                    f"binds {len(clause.parameters)} argument(s); the "
                    f"operation takes {len(parameter_types)}",
                    "qiec-handler-body",
                )
            context = parameters.with_resumption(
                ResumptionType(
                    result=resumed,
                    answer=output,
                    effects=handler.introduced,
                    parameters=handler.parameters,
                )
            )
            for parameter, declared in zip(
                clause.parameters, parameter_types, strict=True
            ):
                if not context.converts(parameter.type, declared):
                    raise type_mismatch(
                        phrase(
                            f"clause {operation.name!r} of handler "
                            f"{handler.name!r} binds {parameter.name!r} at ",
                            mention_static(parameter.type),
                            ", not the declared ",
                            mention_static(declared),
                        ),
                        "qiec-handler-body",
                        expected=declared,
                        actual=parameter.type,
                    )
                context = context.extend(parameter)
            actual = infer_computation(clause.body, self, context)
            if not context.converts(actual.result, output):
                raise type_mismatch(
                    phrase(
                        f"clause {operation.name!r} of handler {handler.name!r} "
                        "answers ",
                        mention_static(actual.result),
                        ", not the declared ",
                        mention_static(output),
                    ),
                    "qiec-handler-body",
                    expected=output,
                    actual=actual.result,
                )
            self._check_introduced(
                handler, actual.effects, context, subject=f"clause {operation.name!r}"
            )
            check_resumption_grade(
                clause.grade,
                resumption_use(clause.body),
                subject=f"clause {operation.name!r} of handler {handler.name!r}",
            )

    def _check_introduced(
        self,
        handler: HandlerDef,
        effects: EffectRow,
        context: CheckContext,
        *,
        subject: str,
    ) -> None:
        """Hold a clause body to the effects its handler introduces.

        Parameters
        ----------
        handler : HandlerDef
            The handler being registered.
        effects : EffectRow
            The row the body performs.
        context : CheckContext
            The scope the body was checked in, whose givens decide
            whether an entry's interface converts to the introduced one.
        subject : str
            The clause, named in the diagnostic.

        Raises
        ------
        KernelError
            If the body performs on an instance the handler's introduced
            row does not name, or at another interface.
        """
        covered = all(
            (introduced := handler.introduced.lookup(entry.instance)) is not None
            and context.converts(entry.effect, introduced)
            for entry in effects.entries
        )
        if not covered or (
            effects.tail is not None and handler.introduced.tail is None
        ):
            raise KernelError(
                phrase(
                    f"{subject} of handler ",
                    mention_name(handler.name, quoted=True),
                    " performs ",
                    mention_row(effects, self.instance_names),
                    ", and the handler introduces ",
                    mention_row(handler.introduced, self.instance_names),
                ),
                "qiec-handler-body",
            )

    def register_computation(self, signature: ComputationSignature) -> None:
        """Record a computation's signature so calls can resolve to it.

        Signatures are registered before any body is checked. A call
        therefore resolves whether the callee is declared above or below
        it, and mutual recursion needs no forward declaration.

        Parameters
        ----------
        signature : ComputationSignature
            The signature to record.

        Raises
        ------
        KernelError
            If a computation with this identity is already registered, if
            its telescope shadows a binder, or if a parameter type, the
            result type, or the declared row is ill-formed. A duplicate
            identity is rejected rather than overwritten, since a call
            carrying that identity would otherwise resolve to whichever
            declaration happened to register last.
        """
        if signature.id in self.computations:
            raise KernelError(
                f"computation already registered: {signature.name!r}", "qiec-duplicate"
            )
        scope = StaticScope().extend(
            signature.telescope,
            subject=f"computation {signature.name!r}",
        )
        for parameter in signature.parameters:
            self.validate_type(parameter, scope)
        self.validate_type(signature.result, scope)
        self.validate_effect_row(signature.effects)
        for predicate in signature.predicates:
            for row in _predicate_rows(predicate):
                self.validate_static(row, scope)
        self.computations[signature.id] = signature

    def computation(self, computation: ComputationId) -> ComputationSignature:
        """The registered signature with a given identity.

        Parameters
        ----------
        computation : ComputationId
            The identity to resolve.

        Returns
        -------
        ComputationSignature
            The registered signature.

        Raises
        ------
        KernelError
            If no computation is registered under that identity, which is
            how a call to an undeclared name is caught.
        """
        try:
            return self.computations[computation]
        except KeyError as exc:
            raise KernelError(
                f"unknown computation {computation}", "qiec-call"
            ) from exc

    def constructor(self, constructor: ConstructorId) -> ConstructorDecl:
        """The registered constructor with a given identity.

        Parameters
        ----------
        constructor : ConstructorId
            The identity to resolve.

        Returns
        -------
        ConstructorDecl
            The registered declaration.

        Raises
        ------
        KernelError
            If no constructor is registered under that identity. The
            underlying `KeyError` is wrapped so callers handle one
            kernel error class rather than two.
        """
        try:
            return self.constructors[constructor]
        except KeyError as exc:
            raise KernelError(
                f"unknown constructor {constructor}", "qiec-unbound"
            ) from exc

    def handler(self, handler: HandlerId) -> HandlerDef:
        """The registered handler with a given identity.

        Parameters
        ----------
        handler : HandlerId
            The identity to resolve.

        Returns
        -------
        HandlerDef
            The registered signature.

        Raises
        ------
        KernelError
            If no handler is registered under that identity.
        """
        try:
            return self.handlers[handler]
        except KeyError as exc:
            raise KernelError(f"unknown handler {handler}", "qiec-unbound") from exc

    def operation(self, operation: OperationId) -> tuple[EffectDef, OperationDef]:
        """The operation with a given identity, and its owning interface.

        Parameters
        ----------
        operation : OperationId
            The identity to resolve.

        Returns
        -------
        tuple[EffectDef, OperationDef]
            The interface that declares the operation, and the operation
            itself. The interface comes back too because checking a
            request needs both.

        Raises
        ------
        KernelError
            If no operation is registered under that identity.
        """
        try:
            return self.operations[operation]
        except KeyError as exc:
            raise KernelError(f"unknown operation {operation}", "qiec-unbound") from exc

    def family_for_type(self, type_: TypeApplication) -> FamilyDecl:
        """The indexed family a type application is an instance of.

        Parameters
        ----------
        type_ : TypeApplication
            The applied type whose family to find.

        Returns
        -------
        FamilyDecl
            The family whose type constructor the application names.

        Raises
        ------
        KernelError
            If the application is ill-formed, or names a constructor no
            registered family declares, which is how a case analysis on
            a non-family type is rejected.
        """
        self.validate_static(type_)
        family = self.family_by_type_id(type_.constructor.id)
        if family is not None and family.type_constructor == type_.constructor:
            return family
        raise KernelError(
            f"unknown indexed family type {type_.constructor.name!r}", "qiec-type"
        )


class ResumptionType(QiecModel):
    """The continuation available inside one handler clause body.

    A resumption is not a value and cannot be stored, so it is not a
    local binding. It is a capability of the position instead: available
    inside a clause body and nowhere else.

    Parameters
    ----------
    result : TypeExpr
        What the resumed operation supplies, so a `resume` must carry a
        value of this type.
    answer : TypeExpr
        What resuming produces, which is the clause's own answer type.
    effects : EffectRow
        The row resuming performs.
    parameters : tuple[Local, ...]
        The handler's parameters, a value of each of which a resumption
        carries.
    """

    result: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    answer: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    effects: EffectRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: tuple[Local, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class CheckContext(QiecModel):
    """What is in scope at one point in a term being checked.

    Parameters
    ----------
    locals : tuple[Local, ...]
        Value bindings, innermost last.
    givens : tuple[BranchGiven, ...]
        Equality evidence introduced by enclosing case branches, which is
        what makes an index refinement usable in the branch body.
    static_scopes : tuple[StaticScopeId, ...]
        Static scopes already entered. Tracked so a branch cannot reuse
        an enclosing scope's identity and silently capture its variables.
    static_variables : tuple[StaticVariableId, ...]
        Rigid variables currently active, tracked for the same reason.
    """

    locals: tuple[Local, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    givens: tuple[BranchGiven, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    static_scopes: tuple[StaticScopeId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    static_variables: tuple[StaticVariableId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    resumption: ResumptionType | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    """The continuation, when checking a handler clause body.

    ``None`` everywhere else, which is what makes `resume` outside a
    clause a checker error rather than a term with no meaning.
    """
    rows: RowTheory = dx.field(
        default=EMPTY_ROW_THEORY, opaque=True, extras=OPAQUE_BY_VALUE
    )
    """The row predicates and absences the enclosing computation states."""

    def with_rows(self, rows: RowTheory) -> CheckContext:
        """Return this context under a theory of rows.

        Parameters
        ----------
        rows : RowTheory
            The row predicates and absences in force.

        Returns
        -------
        CheckContext
            The context, with its other bindings unchanged.
        """
        return self.with_(rows=rows)

    def extend(self, local: Local) -> CheckContext:
        """Return this context with one more value binding.

        Parameters
        ----------
        local : Local
            The binding to add.

        Returns
        -------
        CheckContext
            A context carrying the new binding innermost.

        Raises
        ------
        KernelError
            If the name is already bound. Rebinding is rejected rather
            than shadowed, so a name denotes one value throughout a body.
        """
        if any(existing.name == local.name for existing in self.locals):
            raise KernelError(f"local already bound: {local.name!r}", "qiec-duplicate")
        return CheckContext(
            locals=(*self.locals, local),
            givens=self.givens,
            static_scopes=self.static_scopes,
            static_variables=self.static_variables,
            resumption=self.resumption,
            rows=self.rows,
        )

    def with_givens(self, givens: tuple[BranchGiven, ...]) -> CheckContext:
        """Return this context with further equality evidence in scope.

        Parameters
        ----------
        givens : tuple[BranchGiven, ...]
            Evidence a case branch introduces by matching a constructor.

        Returns
        -------
        CheckContext
            A context in which that evidence may be appealed to.
        """
        return CheckContext(
            locals=self.locals,
            givens=(*self.givens, *givens),
            static_scopes=self.static_scopes,
            static_variables=self.static_variables,
            resumption=self.resumption,
            rows=self.rows,
        )

    def with_static_scope(
        self,
        scope: StaticScopeId,
        variables: tuple[StaticVariableId, ...] = (),
    ) -> CheckContext:
        """Return this context inside a fresh static scope.

        Parameters
        ----------
        scope : StaticScopeId
            Identity of the scope being entered.
        variables : tuple[StaticVariableId, ...]
            Rigid variables the scope introduces.

        Returns
        -------
        CheckContext
            A context recording the scope and its variables as active.

        Raises
        ------
        KernelError
            If the scope or one of its variables is already active. Reuse
            would let a branch's rigid variable be confused with an
            enclosing one, which is what keeps branch refinements from
            leaking out of the branch.
        """
        if scope in self.static_scopes:
            raise KernelError(
                "a case branch reused an enclosing static scope", "qiec-malformed"
            )
        if set(variables) & set(self.static_variables):
            raise KernelError(
                "a case branch reused an active static variable", "qiec-malformed"
            )
        return CheckContext(
            locals=self.locals,
            givens=self.givens,
            static_scopes=(*self.static_scopes, scope),
            static_variables=(*self.static_variables, *variables),
            resumption=self.resumption,
            rows=self.rows,
        )

    def with_resumption(self, resumption: ResumptionType) -> CheckContext:
        """Return this context inside a handler clause body.

        Parameters
        ----------
        resumption : ResumptionType
            The continuation the clause body may invoke.

        Returns
        -------
        CheckContext
            A context in which `resume` is available. A clause body
            nested inside another handler's clause replaces the outer
            resumption rather than stacking, since `resume` names the
            innermost clause's continuation and there is no syntax for
            reaching past it.
        """
        return CheckContext(
            locals=self.locals,
            givens=self.givens,
            static_scopes=self.static_scopes,
            static_variables=self.static_variables,
            resumption=resumption,
            rows=self.rows,
        )

    def local_type(self, name: str) -> TypeExpr | None:
        """The type of a value binding in scope.

        Parameters
        ----------
        name : str
            The bound name to resolve.

        Returns
        -------
        TypeExpr or None
            The binding's type, or None when the name is not bound here.
            The innermost binding wins, though `extend` rejects rebinding,
            so at most one can match.
        """
        return next(
            (local.type for local in reversed(self.locals) if local.name == name),
            None,
        )

    def given(self, equality: EqualityId) -> BranchGiven | None:
        """The equality evidence with a given identity, if in scope.

        Parameters
        ----------
        equality : EqualityId
            The identity to resolve.

        Returns
        -------
        BranchGiven or None
            The evidence, or None when it is not in scope, which is how
            an appeal to a refinement outside its branch is caught.
        """
        return next((given for given in self.givens if given.id == equality), None)

    def converts(self, actual: StaticArgument, expected: StaticArgument) -> bool:
        """Whether two static terms are convertible in this context.

        Conversion is the kernel's one type equality. Two terms convert
        when they are equal under the equations the enclosing case
        branches establish, which is what `equal_under` decides: a field
        bound at a constructor's skolem converts to the same type at the
        scrutinee's index once the branch has equated the two. Outside
        every branch there are no givens, and conversion is syntactic
        equality.

        Parameters
        ----------
        actual : StaticArgument
            The term a subterm has.
        expected : StaticArgument
            The term its position requires.

        Returns
        -------
        bool
            True when the givens in scope make the two terms equal, or
            contradict one another (the position is then unreachable).
        """
        return equal_under(actual, expected, given_equations(self.givens))

    def converts_each(
        self,
        actual: tuple[StaticArgument, ...],
        expected: tuple[StaticArgument, ...],
    ) -> bool:
        """Whether two sequences of static terms convert pointwise.

        Parameters
        ----------
        actual : tuple[StaticArgument, ...]
            The terms subterms have, such as a tensor's axes.
        expected : tuple[StaticArgument, ...]
            The terms their positions require.

        Returns
        -------
        bool
            True when the sequences have one length and each pair
            converts under `converts`.
        """
        return len(actual) == len(expected) and all(
            self.converts(left, right)
            for left, right in zip(actual, expected, strict=True)
        )

    def row_converts(self, actual: EffectRow, expected: EffectRow) -> bool:
        """Whether two effect rows convert in this context.

        Parameters
        ----------
        actual : EffectRow
            The row a computation performs.
        expected : EffectRow
            The row its position records.

        Returns
        -------
        bool
            True when the rows name the same lexical instances and tail,
            and each instance's interface application converts under
            `converts`. Instances and tails are identities, so they are
            compared as such; only the interfaces' static arguments can
            be refined by a branch.
        """
        if actual == expected:
            return True
        if actual.tail != expected.tail or tuple(
            entry.instance for entry in actual.entries
        ) != tuple(entry.instance for entry in expected.entries):
            return False
        return all(
            self.converts(left.effect, right.effect)
            for left, right in zip(actual.entries, expected.entries, strict=True)
        )

    def entails_row(self, predicate: RowPredicate) -> bool:
        """Whether the row predicates in scope entail one, under the givens.

        Row entailment compares the types of row entries, so it is held to
        the same conversion as `converts`: the goal and the predicates in
        scope are read under the most general unifier of the branch
        givens, which is what makes two entry types equal exactly when
        they convert.

        Parameters
        ----------
        predicate : RowPredicate
            The predicate an operation needs.

        Returns
        -------
        bool
            True when the predicates in scope entail the goal, or when the
            givens contradict one another (the position is unreachable).
        """
        if entails(predicate, self.rows):
            return True
        equations = given_equations(self.givens)
        if not equations:
            return False
        unifier = solve_equations(equations)
        if unifier is None:
            return True
        theory = RowTheory(
            predicates=tuple(
                substitute_predicate(stated, unifier) for stated in self.rows.predicates
            ),
            lacks=self.rows.lacks,
        )
        return entails(substitute_predicate(predicate, unifier), theory)


def _binder_variable(binder: TypeBinder | IndexBinder | EffectBinder) -> StaticArgument:
    """The variable a binder introduces, for instantiating it by itself.

    An operation's own telescope is instantiated at the variables it
    binds when a clause body is checked, because the clause is checked
    once for every instantiation rather than at a particular one.

    Parameters
    ----------
    binder : TypeBinder or IndexBinder or EffectBinder
        The binder to reflect.

    Returns
    -------
    StaticArgument
        A variable of the binder's own name, kind, and namespace. It
        carries no identity, so it is a declaration binder rather than a
        rigid one and substitution can reach it.
    """
    if isinstance(binder, TypeBinder):
        return TypeVariable(name=binder.name, kind=binder.kind)
    if isinstance(binder, IndexBinder):
        return IndexVariable(name=binder.name, sort=binder.sort)
    return EffectVariable(name=binder.name)


def _sort_matches(expected: IndexSort, actual: IndexSort) -> bool:
    """Whether an index of one sort is acceptable where another is wanted.

    Parameters
    ----------
    expected : IndexSort
        The sort the position requires.
    actual : IndexSort
        The sort the supplied index carries.

    Returns
    -------
    bool
        True when the index is acceptable. Sorts match exactly, except
        that a shape sort of unspecified rank accepts any rank, which is
        what lets a rank-polymorphic binder take a concrete shape.
    """
    if isinstance(expected, ShapeSort) and isinstance(actual, ShapeSort):
        return expected.rank is None or expected.rank == actual.rank
    return expected == actual


def _size_parts(
    term: IndexSum | IndexProduct,
) -> tuple[IndexVariable | IndexProduct, ...]:
    """The immediate parts of a size polynomial: summands or factors.

    Parameters
    ----------
    term : IndexSum or IndexProduct
        A size term.

    Returns
    -------
    tuple[IndexVariable | IndexProduct, ...]
        A sum's summands or a product's factors.
    """
    return term.terms if isinstance(term, IndexSum) else term.factors


def check_static(
    term: StaticArgument,
    scope: StaticScope | None = None,
    *,
    registry: KernelRegistry | None = None,
) -> None:
    """Check the intrinsic kind/sort structure of one static term.

    Parameters
    ----------
    term : StaticArgument
        The static term to check.
    scope : StaticScope or None
        Binders in scope. None checks the term's intrinsic structure
        alone and permits no variable reference, which is the right mode
        for a closed declaration.
    registry : KernelRegistry or None
        Registry to resolve interface applications against. None skips
        that check, leaving only the structural one.

    Raises
    ------
    KernelError
        If the term is ill-kinded, references an unbound or wrongly
        kinded static variable, carries a scoped variable where a
        declaration is expected, or applies a known interface wrongly.
    """
    if registry is not None:
        registry._validate_effect_references(term)
    if isinstance(term, TypeVariable):
        if scope is not None:
            if term.identity is not None:
                raise KernelError(
                    "a scoped type variable cannot occur in a declaration",
                    "qiec-skolem-escape",
                )
            bound_kind = scope.type_kind(term.name)
            if bound_kind is None:
                raise KernelError(
                    f"unbound type variable {term.name!r}", "qiec-unbound"
                )
            if bound_kind != term.kind:
                raise KernelError(
                    f"type variable {term.name!r} has the wrong kind", "qiec-kind"
                )
        return
    if isinstance(term, TypeApplication):
        if len(term.constructor.telescope) != len(term.arguments):
            raise KernelError(
                f"type constructor {term.constructor.name!r} expects "
                f"{len(term.constructor.telescope)} static arguments",
                "qiec-kind",
            )
        for binder, argument in zip(
            term.constructor.telescope,
            term.arguments,
            strict=True,
        ):
            _check_binder_argument(
                binder,
                argument,
                subject=f"argument of type constructor {term.constructor.name!r}",
            )
            check_static(argument, scope)
        return
    if isinstance(term, FunctionType):
        check_type(term.parameter, scope)
        check_type(term.result, scope)
        for entry in term.effects.entries:
            check_static(entry.effect, scope, registry=registry)
        return
    if isinstance(term, RecordType | VariantType):
        check_static(term.row, scope, registry=registry)
        return
    if isinstance(term, TypeRow):
        for field in term.fields:
            check_type(field.type, scope, registry=registry)
        if term.tail is not None:
            check_static(term.tail, scope)
            if term.tail.kind != DATA_ROW:
                raise KernelError(
                    f"the tail {term.tail.name!r} of a row must have kind Row",
                    "qiec-kind",
                )
        return
    if isinstance(term, EqualityType):
        check_static(term.left, scope)
        check_static(term.right, scope)
        if isinstance(
            term.kind,
            (NatSort, TextSort, IntSort, ShapeSort, ContextSort, UserIndexSort),
        ):
            index_nodes = (
                IndexVariable,
                IndexLiteral,
                AbstractAxisExtent,
                IndexConstructor,
                IndexInstantiation,
                IndexSum,
                IndexProduct,
                ShapeIndex,
            )
            if not isinstance(term.left, index_nodes) or not isinstance(
                term.right, index_nodes
            ):
                raise KernelError(
                    "index equality endpoints must be index terms", "qiec-kind"
                )
            if not _sort_matches(term.kind, index_sort(term.left)):  # type: ignore[arg-type]
                raise KernelError(
                    "left equality endpoint has the wrong index sort", "qiec-index"
                )
            if not _sort_matches(term.kind, index_sort(term.right)):  # type: ignore[arg-type]
                raise KernelError(
                    "right equality endpoint has the wrong index sort", "qiec-index"
                )
        else:
            if (
                static_kind(term.left) != term.kind
                or static_kind(term.right) != term.kind
            ):
                raise KernelError("equality endpoints have the wrong kind", "qiec-kind")
        return
    if isinstance(term, EffectRef):
        for argument in term.arguments:
            check_static(argument, scope)
        return
    if isinstance(term, EffectVariable):
        if scope is not None:
            if term.identity is not None:
                raise KernelError(
                    "a scoped effect variable cannot occur in a declaration",
                    "qiec-skolem-escape",
                )
            if term.name not in scope.effects:
                raise KernelError(
                    f"unbound effect variable {term.name!r}", "qiec-unbound"
                )
        return
    if isinstance(term, IndexSum | IndexProduct):
        for argument in _size_parts(term):
            check_static(argument, scope)
        return
    if isinstance(term, IndexConstructor):
        for argument in term.arguments:
            check_static(argument, scope)
        return
    if isinstance(term, IndexInstantiation):
        for part in (term.body, *term.values):
            check_static(part, scope)
        return
    if isinstance(term, ShapeIndex):
        index_sort(term)
        for dimension in term.dimensions:
            check_static(dimension, scope)
        return
    if isinstance(term, AbstractAxisExtent):
        check_static(term.axis, scope)
        return
    if isinstance(term, IndexVariable):
        if term.size_of is not None:
            # An abstract family's size is bound by no binder; whether the
            # family is an abstract alphabet here is the axis check's.
            if term.sort != NAT:
                raise KernelError(
                    phrase("the size ", mention_static(term), " is not a Nat"),
                    "qiec-index",
                )
            return
        if scope is not None:
            if term.identity is not None:
                raise KernelError(
                    "a scoped index variable cannot occur in a declaration",
                    "qiec-skolem-escape",
                )
            bound_sort = scope.index_sort(term.name)
            if bound_sort is None:
                raise KernelError(
                    f"unbound index variable {term.name!r}", "qiec-unbound"
                )
            if not _sort_matches(bound_sort, term.sort):
                raise KernelError(
                    f"index variable {term.name!r} has the wrong sort", "qiec-index"
                )
        return
    if isinstance(term, IndexLiteral):
        return
    raise InternalInvariantError(f"unknown static term {term!r}")


def check_type(
    type_: TypeExpr,
    scope: StaticScope | None = None,
    *,
    registry: KernelRegistry | None = None,
) -> None:
    """Check that a type expression is intrinsically well-kinded.

    Parameters
    ----------
    type_ : TypeExpr
        The type expression to check.
    scope : StaticScope or None
        Binders in scope, or None for a closed type.
    registry : KernelRegistry or None
        Registry to resolve interface applications against, or None.

    Raises
    ------
    KernelError
        If the expression is ill-kinded, or is a well-formed static term
        that is not a type, such as an index where a type is required.
    """
    check_static(type_, scope, registry=registry)
    if static_kind(type_) != TYPE:
        raise KernelError(
            phrase("expected a type, got ", mention_static(type_)), "qiec-kind"
        )


def _check_binder_argument(
    binder: TypeBinder | IndexBinder | EffectBinder,
    argument: StaticArgument,
    *,
    subject: str,
) -> None:
    """Check one static argument against the binder it instantiates.

    Parameters
    ----------
    binder : TypeBinder or IndexBinder or EffectBinder
        The binder being instantiated, which fixes the class of argument
        allowed and the kind or sort it must carry.
    argument : StaticArgument
        The supplied argument.
    subject : str
        What is being checked, named in any diagnostic so the error
        points at the source position rather than at the binder.

    Raises
    ------
    KernelError
        If the argument is of the wrong static class for the binder, or
        of the right class but the wrong kind or index sort.
    """
    if isinstance(binder, TypeBinder):
        if not isinstance(
            argument,
            (
                TypeVariable,
                TypeApplication,
                FunctionType,
                EqualityType,
                RecordType,
                VariantType,
                TypeRow,
            ),
        ):
            raise KernelError(f"{subject} must be a type argument", "qiec-kind")
        try:
            actual = static_kind(argument)
        except TypeError as error:
            raise KernelError(
                f"{subject} must be a type argument", "qiec-kind"
            ) from error
        if actual != binder.kind:
            raise KernelError(f"{subject} has the wrong kind", "qiec-kind")
        return
    if isinstance(binder, IndexBinder):
        if not isinstance(
            argument,
            (
                IndexVariable,
                IndexLiteral,
                AbstractAxisExtent,
                IndexConstructor,
                IndexInstantiation,
                IndexSum,
                IndexProduct,
                ShapeIndex,
            ),
        ):
            raise KernelError(f"{subject} must be an index argument", "qiec-kind")
        if not _sort_matches(binder.sort, index_sort(argument)):
            raise KernelError(f"{subject} has the wrong index sort", "qiec-index")
        return
    if not isinstance(argument, (EffectRef, EffectVariable)):
        raise KernelError(f"{subject} must be an effect argument", "qiec-kind")


def check_evidence(evidence: EqualityEvidence, context: CheckContext) -> EqualityType:
    """Check an appeal to equality evidence and return what it proves.

    Parameters
    ----------
    evidence : EqualityEvidence
        The appeal being made, either reflexivity or an appeal to a
        branch given.
    context : CheckContext
        Scope the appeal is made in, which decides whether a branch given
        is still available.

    Returns
    -------
    EqualityType
        The equality the evidence establishes.

    Raises
    ------
    KernelError
        If the stated equality is ill-kinded, if reflexivity is claimed
        between unequal endpoints, if a branch given is appealed to
        outside its branch or with an equality other than the one it
        carries, or if the evidence is of an unknown class.
    """
    check_type(evidence.equality)
    if isinstance(evidence, Reflexivity):
        if evidence.equality.left != evidence.equality.right:
            raise KernelError(
                "reflexivity evidence has unequal endpoints", "qiec-index"
            )
        return evidence.equality
    if isinstance(evidence, BranchGiven):
        available = context.given(evidence.id)
        if available is None or available.equality != evidence.equality:
            raise KernelError(
                "branch equality evidence escaped or was forged", "qiec-skolem-escape"
            )
        return evidence.equality
    raise InternalInvariantError(f"unknown equality evidence {evidence!r}")


def _check_literal(value: object, type_: TypeExpr) -> None:
    """Check a literal's runtime value against its declared type.

    Parameters
    ----------
    value : object
        The literal's value.
    type_ : TypeExpr
        The type it claims.

    Raises
    ------
    KernelError
        If the value does not inhabit the type, or the type is outside
        the literal-supporting set. Booleans are rejected where `Int` or
        `Real` is claimed even though Python treats them as numbers,
        since the kernel keeps the two apart.
    """
    if type_ == UNIT:
        if value is not None:
            raise KernelError("Unit literals must be None", "qiec-value")
        return
    if type_ == BOOL:
        if not isinstance(value, bool):
            raise KernelError("Bool literal has a non-boolean value", "qiec-value")
        return
    if type_ == INT:
        if not isinstance(value, int) or isinstance(value, bool):
            raise KernelError("Int literal has a non-integer value", "qiec-value")
        return
    if type_ == REAL:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise KernelError("Real literal has a non-numeric value", "qiec-value")
        return
    if type_ == STRING:
        if not isinstance(value, str):
            raise KernelError("String literal has a non-string value", "qiec-value")
        return
    extent = fin_extent(type_)
    if extent is not None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise KernelError(
                phrase(mention_static(type_), " literal has a non-integer value"),
                "qiec-value",
            )
        if not 0 <= value < guaranteed_size(extent):
            raise KernelError(
                phrase(
                    f"{value} is not an element of ",
                    mention_static(type_),
                    " under every "
                    "value of its static variables; an element of Fin n is below n",
                ),
                "qiec-value",
            )
        return
    raise KernelError(
        "literal values are restricted to Unit, Bool, Int, Real, String, and Fin n",
        "qiec-value",
    )


def _combine_substitutions(
    first: StaticSubstitution,
    second: StaticSubstitution,
) -> StaticSubstitution:
    """Concatenate two static substitutions.

    Parameters
    ----------
    first : StaticSubstitution
        The outer substitution.
    second : StaticSubstitution
        The inner one, applied in the scope the first has already opened.

    Returns
    -------
    StaticSubstitution
        One substitution carrying both sets of bindings across all three
        static namespaces.
    """
    return StaticSubstitution(
        types=(*first.types, *second.types),
        indices=(*first.indices, *second.indices),
        effects=(*first.effects, *second.effects),
    )


def _computation_static_scopes(computation: Computation) -> tuple[StaticScopeId, ...]:
    """Every static scope a computation opens, including nested ones.

    Parameters
    ----------
    computation : Computation
        The term to walk.

    Returns
    -------
    tuple[StaticScopeId, ...]
        The scopes in traversal order. Only case branches open one, so a
        computation without case analysis contributes nothing.

    Raises
    ------
    KernelError
        If the term is of an unknown computation class.
    """
    scopes: list[StaticScopeId] = []
    pending: list[Computation] = [computation]
    while pending:
        term = pending.pop()
        if isinstance(
            term,
            Return
            | Perform
            | Call
            | ApplyPure
            | CallAddress
            | InstanceAddress
            | HandlerReturnAddress
            | Resume,
        ):
            continue
        if isinstance(term, NewInstance | WithTraceAddresses | Mask):
            pending.append(term.body)
        elif isinstance(term, Bind):
            pending.append(term.then)
            pending.append(term.first)
        elif isinstance(term, Handle):
            pending.append(term.computation)
        elif isinstance(term, If):
            pending.append(term.otherwise)
            pending.append(term.then)
        elif isinstance(term, Case):
            for branch in reversed(term.branches):
                pending.append(branch.body)
                scopes.append(branch.scope)
            if term.otherwise is not None:
                pending.append(term.otherwise)
        elif isinstance(term, VariantCase | SumCase):
            pending.extend(branch.body for branch in term.branches)
        elif isinstance(term, VariantSplit):
            pending.extend((term.left.body, term.right.body))
        elif isinstance(term, LetRec):
            pending.append(term.body)
            pending.extend(binding.function.body for binding in term.bindings)
        elif isinstance(term, Traverse | Loop):
            pending.append(term.body)
        elif not isinstance(term, Apply):
            raise InternalInvariantError(f"unknown computation term {term!r}")
    return tuple(scopes)


def _static_variable_identities(
    term: StaticArgument,
) -> tuple[StaticVariableId, ...]:
    """Every scoped static variable occurring in a term.

    Parameters
    ----------
    term : StaticArgument
        The term to walk.

    Returns
    -------
    tuple[StaticVariableId, ...]
        Identities of the scoped variables found. A variable with no
        identity is a declaration binder rather than a rigid branch
        variable and is not reported, since only the latter can escape.
    """
    if isinstance(term, TypeVariable | IndexVariable | EffectVariable):
        return (term.identity,) if term.identity is not None else ()
    if isinstance(term, IndexSum | IndexProduct):
        return tuple(
            identity
            for argument in _size_parts(term)
            for identity in _static_variable_identities(argument)
        )
    if isinstance(term, TypeApplication | EffectRef | IndexConstructor):
        return tuple(
            identity
            for argument in term.arguments
            for identity in _static_variable_identities(argument)
        )
    if isinstance(term, IndexInstantiation):
        return tuple(
            identity
            for part in (term.body, *term.values)
            for identity in _static_variable_identities(part)
        )
    if isinstance(term, FunctionType):
        return (
            *_static_variable_identities(term.parameter),
            *_static_variable_identities(term.result),
        )
    if isinstance(term, EqualityType):
        return (
            *_static_variable_identities(term.left),
            *_static_variable_identities(term.right),
        )
    if isinstance(term, ShapeIndex):
        return tuple(
            identity
            for dimension in term.dimensions
            for identity in _static_variable_identities(dimension)
        )
    return ()


def _check_static_variable_scope(
    term: StaticArgument,
    context: CheckContext,
    *,
    subject: str,
) -> None:
    """Reject a term mentioning a rigid variable that is out of scope.

    This is what confines a case branch's index refinement to the branch:
    a variable introduced by matching a constructor may be used inside
    the branch body, and a type escaping the branch may not mention it.

    Parameters
    ----------
    term : StaticArgument
        The term to check, typically a branch's result type or effect
        row.
    context : CheckContext
        Scope the term must be valid in, carrying the active variables.
    subject : str
        What is being checked, named in any diagnostic.

    Raises
    ------
    KernelError
        If the term mentions a rigid variable not active in `context`.
    """
    escaped = set(_static_variable_identities(term)) - set(context.static_variables)
    if escaped:
        raise KernelError(
            f"{subject} contains a static variable that escapes its case branch",
            "qiec-skolem-escape",
        )


def _checked_computation_type(
    effects: EffectRow,
    result: TypeExpr,
    registry: KernelRegistry,
    context: CheckContext,
) -> ComputationType:
    """Assemble a computation type and check it is legal where it stands.

    Parameters
    ----------
    effects : EffectRow
        The row the computation performs.
    result : TypeExpr
        The value it returns.
    registry : KernelRegistry
        Registry the two strata are validated against.
    context : CheckContext
        Scope the type must be valid in.

    Returns
    -------
    ComputationType
        The assembled type.

    Raises
    ------
    KernelError
        If either stratum is ill-formed, or if the result type or an
        effect mentions a rigid variable that does not survive out to
        this point.
    """
    if registry.elaborated:
        # A request to an elaborated instance, directly or through a call,
        # becomes its elaboration, so it performs what that introduces.
        effects = elaborated_row(effects, registry.elaborated)
    type_ = ComputationType(effects=effects, result=result)
    registry.validate_computation_type(type_)
    _check_static_variable_scope(result, context, subject="computation result type")
    for entry in effects.entries:
        _check_static_variable_scope(
            entry.effect,
            context,
            subject="computation effect row",
        )
    return type_


def _parameter_expectation(
    parameter: FamilyParameter,
    actual: TypeExpr,
    plate: PlateShape = PlateShape(),
    event_rank: int = 0,
) -> str | None:
    """Explain why a value's type does not fit a family parameter.

    Parameters
    ----------
    parameter : FamilyParameter
        The parameter, whose constraint and rank fix the admissible
        types.
    actual : TypeExpr
        The supplied value's type.
    plate : PlateShape
        The plate the family is constructed over. A parameter may carry
        the plate's axes, all of them in order, before its own.
    event_rank : int
        Native distribution event rank. Its trailing plate event dimensions
        belong to each variate, not to the parameter's leading batch axes.

    Returns
    -------
    str | None
        ``None`` when the type fits, else a description of what the
        parameter takes. A ``"sampleable"`` parameter takes any
        ``Sampleable``; a ``"bijection"`` parameter takes a ``Bijection``
        or a chain of them;
        an integer constraint takes ``Int`` and a Boolean one ``Bool``,
        a complex one ``Complex`` or ``Real``, otherwise ``Real``; a parameter of rank ``r`` takes that element
        under ``r`` dimensions, or, over a plate, a scalar broadcast to
        every position or a tensor whose leading dimensions are the
        plate's axes.
    """
    if parameter.constraint == "sampleable":
        if sampled_element(actual) is not None:
            return None
        shape = tensor_shape(actual)
        if (
            shape is not None
            and len(shape[1]) == 1
            and sampled_element(shape[0]) is not None
        ):
            return None
        return "a Sampleable, or a vector of them"
    if parameter.constraint == "bijection":
        if bijection_chain(actual) is not None:
            return None
        return (
            "a Bijection, or a tuple of them each taking the shape the one "
            "before it returns"
        )
    if parameter.constraint == "numeric":
        if actual in (INT, REAL):
            return None
        shape = tensor_shape(actual)
        if shape is not None and shape[0] in (INT, REAL):
            return None
        return "an Int or a Real"
    element = constraint_element(parameter.constraint)
    fields = (COMPLEX, REAL) if element == COMPLEX else (element,)
    native = min(event_rank, len(plate.event))
    event_batch = plate.event[:-native] if native else plate.event
    axes = tuple(axis.size for axis in (*plate.batch, *event_batch))
    if actual in fields and (
        parameter.rank == 0
        or (parameter.scalar_broadcast and (plate.batch or plate.event))
    ):
        return None
    shape = tensor_shape(actual)
    if shape is not None and shape[0] in fields:
        leading = len(shape[1]) - parameter.rank
        if leading == 0:
            return None
        if leading > 0 and tuple(shape[1][:leading]) == axes:
            return None
    if parameter.rank == 0 and not axes:
        return f"a {element.constructor.name}"
    return f"a {element.constructor.name} tensor of rank {parameter.rank}" + (
        ", or one whose leading dimensions follow the plate" if axes else ""
    )


def _plated_sample_type(
    value: DistributionValue,
    family: DistributionFamily,
    argument_types: Mapping[str, TypeExpr],
    *,
    families: Mapping[str, DistributionFamily] = FAMILIES,
) -> TypeExpr:
    """The sample type of a construction, from its plate and arguments.

    Parameters
    ----------
    value : DistributionValue
        The construction.
    family : DistributionFamily
        Its family.
    argument_types : Mapping[str, TypeExpr]
        The inferred types of the supplied parameters.

    Returns
    -------
    TypeExpr
        ``Sampleable[E]`` where ``E`` is the family's element under the
        plate's batch axes, its event axes, and the family's own event
        dimensions; the family's own dimensions come from the trailing
        event axes when the plate names enough of them, else from the
        parameter the registry names as their source.

    Raises
    ------
    KernelError
        If the event shape cannot be read off the plate or the source
        parameter, or the two disagree.
    """
    element = family.element
    numeric = next(
        (item.name for item in family.parameters if item.constraint == "numeric"),
        None,
    )
    if numeric is not None and numeric in argument_types:
        # An atom samples what its value is: an integer atom is a mass on
        # the integers, a real one on the reals.
        atom_type = argument_types[numeric]
        shape = tensor_shape(atom_type)
        element = shape[0] if shape is not None else atom_type
    if family.compositional:
        # A measure built from another samples what that one samples: the
        # base of a restriction or normalization, the components of a
        # mixture, whichever the family names.
        for name in ("base", "component"):
            source_type = argument_types.get(name)
            if source_type is None:
                continue
            inner = sampled_element(source_type)
            if inner is None:
                shape = tensor_shape(source_type)
                inner = sampled_element(shape[0]) if shape is not None else None
            if inner is not None:
                element = inner
            break
        element = _pushed_element(value.name, family, argument_types, element)
        if _holds_structured_values(element):
            if family.carried_law is None:
                raise KernelError(
                    phrase(
                        f"{value.name} is built from laws of numbers, and this law "
                        "samples ",
                        mention_static(element),
                        " values, which are not numbers",
                    ),
                    "qiec-distribution",
                )
            if axes := (*value.plate.batch, *value.plate.event):
                raise KernelError(
                    phrase(
                        "the law samples one ",
                        mention_static(element),
                        " value, which is not a number, and a draw over ",
                        ", ".join(axis.name for axis in axes),
                        " needs a law of numbers; draw one value at a site",
                    ),
                    "qiec-distribution",
                )
    inherited: tuple[IndexTerm, ...] = ()
    if family.compositional:
        from quivers.qiec._distribution_axes import distribution_axes

        try:
            distribution_axes(value, families=families)
        except (TypeError, ValueError) as error:
            raise KernelError(str(error), "qiec-distribution") from error
        shape = tensor_shape(element)
        if shape is not None:
            element, inherited = shape
    element_name = (
        element.constructor.name
        if isinstance(element, TypeApplication)
        else repr(element)
    )
    plate = value.plate
    actual_shapes: dict[str, tuple[IndexTerm, ...]] = {}
    for parameter in family.parameters:
        actual = argument_types.get(parameter.name)
        shape = tensor_shape(actual) if actual is not None else None
        if parameter.rank == 0:
            if actual is not None:
                actual_shapes[parameter.name] = ()
        elif shape is not None and len(shape[1]) >= parameter.rank:
            actual_shapes[parameter.name] = tuple(shape[1][-parameter.rank :])
    event_axes = tuple(axis.size for axis in plate.event)
    if family.event_rank and event_axes and len(event_axes) < family.event_rank:
        raise KernelError(
            f"family {value.name!r} needs {family.event_rank} native event axes",
            "qiec-distribution",
        )
    declared = (
        event_axes[-family.event_rank :] if family.event_rank and event_axes else None
    )
    if family.event_rank == 0:
        declared = ()
    signature = family.effective_shape_signature
    try:
        written = signature.written_indices(value.static_arguments)
    except ValueError as error:
        raise KernelError(
            f"distribution {family.name!r}: {error}", "qiec-distribution"
        ) from error
    # A signature read off ranks and event dimensions names its own axes; one
    # a family states has binders a construction may have to write.
    if family.shape_signature is not None and not written:
        try:
            unfixed = open_binders_text(
                signature, undetermined_binders(signature, actual_shapes, declared)
            )
        except (ValueError, TypeError) as error:
            raise KernelError(
                f"distribution {family.name!r}: {error}", "qiec-distribution"
            ) from error
        if unfixed is not None:
            raise KernelError(
                f"distribution {family.name!r}: {unfixed}", "qiec-distribution"
            )
    try:
        try:
            natural = match_family_shapes(
                signature, actual_shapes, declared, value.static_arguments
            )
        except ValueError as error:
            if (
                "requires further extent evidence" not in str(error)
                or family.event_sources
                or declared is not None
            ):
                raise
            claimed = sampled_element(value.result_type)
            shape = tensor_shape(claimed) if claimed is not None else None
            if (
                shape is None
                or shape[0] != element
                or len(shape[1]) != len(plate.batch) + family.event_rank
            ):
                raise ValueError(
                    f"family event requires a {element_name} tensor of rank {family.event_rank}"
                ) from error
            natural = match_family_shapes(
                signature,
                actual_shapes,
                tuple(shape[1][len(plate.batch) :]),
                value.static_arguments,
            )
    except (ValueError, TypeError) as error:
        raise KernelError(
            f"parameters {', '.join(argument_types)} of {family.name!r} have incompatible event extents: {error}",
            "qiec-distribution",
        ) from error
    event: tuple[IndexTerm, ...] = (
        event_axes if event_axes or not family.event_rank else natural
    )
    batch = tuple(axis.size for axis in plate.batch)
    dimensions = (*batch, *event, *inherited)
    if not dimensions:
        return sampleable_type(element)
    return sampleable_type(tensor_type(element, dimensions))


def _infer_tensor(
    value: TensorValue, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Type a tensor construction against its claimed ``Tensor`` type.

    Parameters
    ----------
    value : TensorValue
        The construction.
    registry : KernelRegistry
        The module's declarations.
    context : CheckContext
        Value bindings in scope.

    Returns
    -------
    TypeExpr
        The claimed type, once every entry has the slice type it fixes.

    Raises
    ------
    KernelError
        If the claimed type is not a literal-shaped ``Tensor``, the entry
        count differs from the leading dimension, or an entry's type is
        not the slice type (the element type at rank one, the tensor one
        rank lower otherwise).
    """
    split = tensor_shape(value.result_type)
    if split is None:
        raise KernelError(
            phrase(
                "tensor construction claims non-tensor type ",
                mention_static(value.result_type),
            ),
            "qiec-primitive",
        )
    element, dimensions = split
    if not dimensions:
        raise KernelError(
            "tensor construction claims a rank-zero tensor type", "qiec-primitive"
        )
    leading = dimensions[0]
    if not (isinstance(leading, IndexLiteral) and isinstance(leading.value, int)):
        raise KernelError(
            f"tensor construction claims a leading dimension {leading!r} that is "
            "not a literal",
            "qiec-primitive",
        )
    if leading.value != len(value.items):
        raise KernelError(
            f"tensor construction has {len(value.items)} entries along a leading "
            f"dimension of {leading.value}",
            "qiec-primitive",
        )
    slice_type: TypeExpr = (
        element if len(dimensions) == 1 else tensor_type(element, dimensions[1:])
    )
    for position, item in enumerate(value.items):
        actual = infer_value(item, registry, context)
        if not context.converts(actual, slice_type):
            raise KernelError(
                phrase(
                    f"tensor entry {position} has type ",
                    mention_static(actual),
                    ", not the slice type ",
                    mention_static(slice_type),
                ),
                "qiec-primitive",
            )
    registry.validate_type(value.result_type)
    _check_static_variable_scope(value.result_type, context, subject="tensor type")
    return value.result_type


def _infer_gather(
    value: Gather, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Type a selection along a tensor's outermost axis.

    Parameters
    ----------
    value : Gather
        The selection.
    registry : KernelRegistry
        The module's declarations.
    context : CheckContext
        Value bindings in scope.

    Returns
    -------
    TypeExpr
        The slice type for an ``Int`` index, or a tensor of slices shaped
        like an ``Int`` tensor index.

    Raises
    ------
    KernelError
        If the value is not a tensor, the index is neither an ``Int`` nor
        a tensor of them, or the claimed type is not the selection's.
    """
    source = tensor_shape(infer_value(value.value, registry, context))
    if source is None:
        raise KernelError("gather selects from a Tensor", "qiec-primitive")
    element, dimensions = source
    rest = dimensions[1:]
    index = infer_value(value.index, registry, context)
    if context.converts(index, INT):
        expected: TypeExpr = element if not rest else tensor_type(element, rest)
    else:
        index_shape = tensor_shape(index)
        if index_shape is None or not context.converts(index_shape[0], INT):
            raise KernelError(
                f"gather indexes with an Int or an Int tensor, not {index!r}",
                "qiec-primitive",
            )
        expected = tensor_type(element, (*index_shape[1], *rest))
    if not context.converts(value.result_type, expected):
        raise KernelError(
            phrase(
                "gather has type ",
                mention_static(expected),
                ", not the claimed ",
                mention_static(value.result_type),
            ),
            "qiec-primitive",
        )
    registry.validate_type(expected)
    _check_static_variable_scope(expected, context, subject="gather type")
    return expected


def _infer_segment_sum(
    value: SegmentSum, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Type per-group totals of a weight vector.

    Parameters
    ----------
    value : SegmentSum
        The totals.
    registry : KernelRegistry
        The module's declarations.
    context : CheckContext
        Value bindings in scope.

    Returns
    -------
    TypeExpr
        ``LogWeight[Fin groups]``.

    Raises
    ------
    KernelError
        If the weights and the index are not vectors of one length, or
        the claimed type is not a weight vector over the groups.
    """
    weights = tensor_shape(infer_value(value.value, registry, context))
    index = tensor_shape(infer_value(value.index, registry, context))
    if (
        weights is None
        or index is None
        or not context.converts(weights[0], LOG_WEIGHT)
        or not context.converts(index[0], INT)
        or len(weights[1]) != 1
        or len(index[1]) != 1
        or not context.converts(weights[1][0], index[1][0])
    ):
        raise KernelError(
            "a segment sum takes a LogWeight tensor and an Int tensor of one length",
            "qiec-distribution",
        )
    expected = tensor_type(LOG_WEIGHT, (value.groups,))
    if not context.converts(value.result_type, expected):
        raise KernelError(
            phrase(
                "segment sum has type ",
                mention_static(expected),
                ", not the claimed ",
                mention_static(value.result_type),
            ),
            "qiec-distribution",
        )
    registry.validate_type(expected)
    _check_static_variable_scope(expected, context, subject="segment sum type")
    return expected


def _infer_table_map(
    value: TableMap, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Type one head of a table-indexed parameter map.

    Parameters
    ----------
    value : TableMap
        The head.
    registry : KernelRegistry
        The module's declarations.
    context : CheckContext
        Value bindings in scope.

    Returns
    -------
    TypeExpr
        ``Real[Fin rows]``, or ``Real`` for a one-column head.

    Raises
    ------
    KernelError
        If the table is not a real matrix, the index not an ``Int``,
        the block lies outside the table's columns, or the claimed type
        is not the head's.
    """
    table = tensor_shape(infer_value(value.table, registry, context))
    if table is None or not context.converts(table[0], REAL) or len(table[1]) != 2:
        raise KernelError(
            "a table map's table is a Real tensor of rank 2", "qiec-primitive"
        )
    if not context.converts(infer_value(value.index, registry, context), INT):
        raise KernelError("a table map's index is an Int", "qiec-primitive")
    if value.rows <= 0 or value.row_offset < 0:
        raise KernelError(
            "a table map's block needs a nonnegative offset and positive width",
            "qiec-primitive",
        )
    columns = table[1][1]
    if isinstance(columns, IndexLiteral) and isinstance(columns.value, int):
        if value.row_offset + value.rows > columns.value:
            raise KernelError(
                "a table map's block lies outside its table", "qiec-primitive"
            )
    expected: TypeExpr = (
        REAL
        if value.rows == 1
        else tensor_type(REAL, (IndexLiteral(value=value.rows, sort=NAT),))
    )
    if not context.converts(value.result_type, expected):
        raise KernelError(
            phrase(
                "table map has type ",
                mention_static(expected),
                ", not the claimed ",
                mention_static(value.result_type),
            ),
            "qiec-primitive",
        )
    return expected


def _infer_affine_map(
    value: AffineMap, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Type one head of an affine parameter map.

    Parameters
    ----------
    value : AffineMap
        The head.
    registry : KernelRegistry
        The module's declarations.
    context : CheckContext
        Value bindings in scope.

    Returns
    -------
    TypeExpr
        ``Real[Fin rows]``, or ``Real`` for a one-row head.

    Raises
    ------
    KernelError
        If the weight is not a real matrix, the bias not a real vector,
        a source not a real scalar or vector, the block lies outside the
        weight, the sources' widths do not fill the weight's columns, or
        the claimed type is not the head's.
    """
    weight = tensor_shape(infer_value(value.weight, registry, context))
    bias = tensor_shape(infer_value(value.bias, registry, context))
    if weight is None or not context.converts(weight[0], REAL) or len(weight[1]) != 2:
        raise KernelError(
            "an affine map's weight is a Real tensor of rank 2", "qiec-primitive"
        )
    if bias is None or not context.converts(bias[0], REAL) or len(bias[1]) != 1:
        raise KernelError(
            "an affine map's bias is a Real tensor of rank 1", "qiec-primitive"
        )
    if value.rows <= 0 or value.row_offset < 0:
        raise KernelError(
            "an affine map's block needs a nonnegative offset and positive height",
            "qiec-primitive",
        )
    total_rows, columns = weight[1]
    if isinstance(total_rows, IndexLiteral) and isinstance(total_rows.value, int):
        if value.row_offset + value.rows > total_rows.value:
            raise KernelError(
                "an affine map's block lies outside its weight", "qiec-primitive"
            )
    if not context.converts(bias[1][0], total_rows):
        raise KernelError(
            "an affine map's bias has one entry per weight row", "qiec-primitive"
        )
    width = 0
    for source in value.sources:
        actual = infer_value(source, registry, context)
        if context.converts(actual, REAL):
            width += 1
            continue
        shape = tensor_shape(actual)
        if (
            shape is None
            or not context.converts(shape[0], REAL)
            or len(shape[1]) != 1
            or not isinstance(shape[1][0], IndexLiteral)
            or not isinstance(shape[1][0].value, int)
        ):
            raise KernelError(
                "an affine map's sources are Reals and literal-width real vectors",
                "qiec-primitive",
            )
        width += shape[1][0].value
    if isinstance(columns, IndexLiteral) and columns.value != width:
        raise KernelError(
            f"an affine map's sources fill {width} columns of a {columns.value}-wide "
            "weight",
            "qiec-primitive",
        )
    expected: TypeExpr = (
        REAL
        if value.rows == 1
        else tensor_type(REAL, (IndexLiteral(value=value.rows, sort=NAT),))
    )
    if not context.converts(value.result_type, expected):
        raise KernelError(
            phrase(
                "affine map has type ",
                mention_static(expected),
                ", not the claimed ",
                mention_static(value.result_type),
            ),
            "qiec-primitive",
        )
    return expected


def _infer_distribution(
    value: DistributionValue,
    registry: KernelRegistry,
    context: CheckContext,
) -> TypeExpr:
    """Check a distribution construction against the family registry.

    Parameters
    ----------
    value : DistributionValue
        The construction.
    registry : KernelRegistry
        Declarations the argument values are checked against.
    context : CheckContext
        Bindings in scope.

    Returns
    -------
    TypeExpr
        The ``Sampleable`` type the construction claims, once verified.

    Raises
    ------
    KernelError
        If the family is unknown or applied under another family's
        identity, an argument names no parameter or is repeated, an
        argument's type does not fit its parameter, the family's event
        shape cannot be read off the argument that determines it, or the
        claimed result type disagrees with the family's sample type.
    """
    family = registry.distributions.get(value.name)
    if family is None:
        raise KernelError(
            f"unknown distribution family {value.name!r}", "qiec-distribution"
        )
    if family.id != value.family:
        raise KernelError(
            f"family {value.name!r} is applied under the identity of another family",
            "qiec-distribution",
        )
    seen: set[str] = set()
    argument_types: dict[str, TypeExpr] = {}
    for name, argument in value.arguments:
        if name in seen:
            raise KernelError(
                f"family {value.name!r} is given parameter {name!r} twice",
                "qiec-distribution",
            )
        seen.add(name)
        try:
            parameter = family.parameter(name)
        except KeyError as error:
            raise KernelError(
                f"family {value.name!r} has no parameter {name!r}; it takes "
                f"{', '.join(family.parameter_names)}",
                "qiec-distribution",
            ) from error
        actual = infer_value(argument, registry, context)
        parameter_plate = value.plate
        if family.compositional:
            from quivers.qiec._distribution_axes import distribution_axes

            try:
                batch, event = distribution_axes(value, families=registry.distributions)
                parameter_plate = PlateShape(batch=batch, event=event)
            except (TypeError, ValueError) as error:
                raise KernelError(str(error), "qiec-distribution") from error
        if parameter.structured_type is not None:
            try:
                sizes = family.effective_shape_signature.written_indices(
                    value.static_arguments
                )
            except ValueError as error:
                raise KernelError(str(error), "qiec-distribution") from error
            wanted = substitute_type(
                parameter.structured_type,
                StaticSubstitution(types=(), indices=tuple(sizes.items()), effects=()),
            )
            expectation = (
                None if context.converts(actual, wanted) else render_static(wanted)
            )
        else:
            expectation = _parameter_expectation(
                parameter, actual, parameter_plate, family.event_rank
            )
        if expectation is not None:
            raise KernelError(
                phrase(
                    f"parameter {name!r} of {value.name!r} has type ",
                    mention_static(actual),
                    f"; it takes {expectation}",
                ),
                "qiec-distribution",
                operand=actual,
            )
        argument_types[name] = actual
    if not value.arguments:
        raise KernelError(
            f"family {value.name!r} is constructed with no parameters",
            "qiec-distribution",
        )
    try:
        _select_parameterization(
            family.name,
            tuple(name for name, _ in value.arguments),
            _semantic_parameterizations(family.name, family.parameter_names),
        )
    except TypeError as error:
        raise KernelError(str(error), "qiec-distribution") from error
    expected = _plated_sample_type(
        value, family, argument_types, families=registry.distributions
    )
    reading = class_reading(family, argument_types, expected)
    if reading is not None and context.converts(value.result_type, reading):
        expected = reading
    if not context.converts(value.result_type, expected):
        raise KernelError(
            phrase(
                f"family {value.name!r} produces ",
                mention_static(expected),
                ", not the claimed ",
                mention_static(value.result_type),
            ),
            "qiec-distribution",
        )
    registry.validate_type(expected)
    _check_static_variable_scope(expected, context, subject="distribution type")
    for size in value.static_arguments:
        _check_static_variable_scope(
            size, context, subject=f"static argument of {value.name!r}"
        )
    return expected


def class_reading(
    family: DistributionFamily,
    argument_types: Mapping[str, TypeExpr],
    sample_type: TypeExpr,
) -> TypeExpr | None:
    """A class family's sample type read at the finite set of its classes.

    A family whose registry record names a class count
    ([`DistributionFamily.class_count`][quivers.qiec.families.DistributionFamily])
    draws a position among ``K`` classes, ``K`` the last extent of the
    named parameter. Read at a finite set of ``K`` elements, the same
    position is an element of ``Fin K``: the reading changes the type and
    leaves the held value as it is. A construction claims the reading in
    its ``Sampleable`` type. A class axis named by a finite type counts the
    type's elements.

    Parameters
    ----------
    family : DistributionFamily
        The family.
    argument_types : Mapping[str, TypeExpr]
        The inferred types of the supplied parameters.
    sample_type : TypeExpr
        The construction's ``Sampleable`` type in the family's own element,
        from `_plated_sample_type`.

    Returns
    -------
    TypeExpr | None
        The ``Sampleable`` type with each element ``Fin K``, or ``None``
        when the family names no class count or no supplied class
        parameter has a class axis.

    Raises
    ------
    ValueError
        If the family names a class count and ``sample_type`` is not a
        ``Sampleable`` of integer positions (`read_as_classes`).
    """
    classes = next(
        (
            shape[1][-1]
            for name in family.class_count
            if name in argument_types
            and (shape := tensor_shape(argument_types[name])) is not None
            and shape[1]
        ),
        None,
    )
    if classes is None:
        return None
    if isinstance(classes, AxisExtent | AbstractAxisExtent):
        classes = dimension_size(classes)
    return read_as_classes(sample_type, classes)


def read_as_classes(sample_type: TypeExpr, classes: IndexTerm) -> TypeApplication:
    """A ``Sampleable`` of integer positions read at a finite set of classes.

    Each position, alone or as an entry of a plated tensor, is read as an
    element of ``Fin K`` for ``K`` the number of classes; the held value
    is unchanged. The checker reads a class family's sample type at the
    count its arguments state (`class_reading`); the elaborator reads a
    kernel's draw at its codomain's size, and the checker then holds the
    construction to the count its arguments state.

    Parameters
    ----------
    sample_type : TypeExpr
        A ``Sampleable`` type whose element is ``Int`` or a tensor of
        ``Int``.
    classes : IndexTerm
        The number of classes, ``K``.

    Returns
    -------
    TypeApplication
        The ``Sampleable`` type with each element ``Fin K``.

    Raises
    ------
    ValueError
        If ``sample_type`` is not a ``Sampleable`` of integer positions.
        The registry admits a class count only for a family that draws one
        integer (`DistributionFamily.class_count`), so this is a defect of
        the caller, not of a program.
    """
    element = sampled_element(sample_type)
    shape = tensor_shape(element) if element is not None else None
    if element == INT:
        return sampleable_type(fin_type(classes))
    if shape is not None and shape[0] == INT:
        return sampleable_type(tensor_type(fin_type(classes), shape[1]))
    raise ValueError(
        f"{render_static(sample_type)} is not a Sampleable of integer positions, "
        "so it has no reading at a finite set of classes"
    )


def _pushed_element(
    name: str,
    family: DistributionFamily,
    argument_types: Mapping[str, TypeExpr],
    element: TypeExpr,
) -> TypeExpr:
    """The sample type a law pushed through its bijections has.

    Parameters
    ----------
    name : str
        The family's name, for the message.
    family : DistributionFamily
        The family, whose ``"bijection"`` parameters map its samples.
    argument_types : Mapping[str, TypeExpr]
        The inferred types of the supplied parameters.
    element : TypeExpr
        The sample type of the law pushed.

    Returns
    -------
    TypeExpr
        The sample type after every bijection: the element under the
        last bijection's codomain shape.

    Raises
    ------
    KernelError
        If a bijection takes values of another shape than the law samples.
    """
    for parameter in family.parameters:
        actual = argument_types.get(parameter.name)
        if parameter.constraint != "bijection" or actual is None:
            continue
        chain = bijection_chain(actual)
        if chain is None:
            raise KernelError(
                phrase(
                    f"{name} takes a bijection for {parameter.name!r}, not ",
                    mention_static(actual),
                ),
                "qiec-distribution",
            )
        mapped, domain, codomain = chain
        split = tensor_shape(element)
        scalar, shape = (
            (split[0], tuple(split[1])) if split is not None else (element, ())
        )
        if scalar != mapped or shape != domain:
            raise KernelError(
                phrase(
                    f"{name} pushes a law sampling ",
                    mention_static(element),
                    " through a bijection taking ",
                    mention_static(mapped),
                    " values of shape ",
                    mention_static(ShapeIndex(dimensions=domain)),
                ),
                "qiec-distribution",
            )
        element = tensor_type(scalar, codomain) if codomain else scalar
    return element


def _infer_bijector(
    value: BijectorValue,
    registry: KernelRegistry,
    context: CheckContext,
) -> TypeExpr:
    """Check a bijector construction against its registered contract.

    Parameters
    ----------
    value : BijectorValue
        The construction.
    registry : KernelRegistry
        Declarations the argument values are checked against.
    context : CheckContext
        Bindings in scope.

    Returns
    -------
    TypeExpr
        The ``Bijection`` type the construction claims, once verified.

    Raises
    ------
    KernelError
        If the bijector is not registered, its parameters are not given
        in the contract's order, an argument's element or rank does not
        fit its parameter, or the claimed shapes are not the ones the
        bijector's shape rule gives.
    """
    entry = registry.bijectors.get(value.bijector)
    if entry is None:
        try:
            entry = bijector_entry(value.bijector)
        except KeyError as error:
            raise KernelError(str(error.args[0]), "qiec-bijector") from error
    contract = entry.contract
    given = tuple(name for name, _ in value.arguments)
    if given != contract.parameter_names:
        raise KernelError(
            f"bijector {value.bijector!r} takes "
            f"({', '.join(contract.parameter_names)}), given ({', '.join(given)})",
            "qiec-bijector",
        )
    shapes: dict[str, tuple[IndexTerm, ...]] = {}
    static: dict[str, int] = {}
    for (name, argument), parameter in zip(
        value.arguments, contract.parameters, strict=True
    ):
        actual = infer_value(argument, registry, context)
        integral = "integer" in parameter.constraint
        wanted = INT if integral else REAL
        split = tensor_shape(actual)
        element, dimensions = (
            (split[0], tuple(split[1])) if split is not None else (actual, ())
        )
        if not context.converts(element, wanted) or len(dimensions) < parameter.rank:
            raise KernelError(
                phrase(
                    f"parameter {name!r} of bijector {value.bijector!r} has type ",
                    mention_static(actual),
                    f"; it takes a {wanted.constructor.name} of rank {parameter.rank}",
                ),
                "qiec-bijector",
                operand=actual,
            )
        shapes[name] = dimensions[len(dimensions) - parameter.rank :]
        if (
            integral
            and isinstance(argument, LiteralValue)
            and isinstance(argument.value, int)
        ):
            static[name] = argument.value
    split = bijection_shapes(value.result_type)
    if split is None or not context.converts(split[0], REAL):
        raise KernelError(
            phrase(
                f"bijector {value.bijector!r} claims ",
                mention_static(value.result_type),
                ", not a Bijection of reals",
            ),
            "qiec-bijector",
        )
    _, domain, codomain = split
    source, target = (codomain, domain) if value.inverted else (domain, codomain)
    try:
        image = entry.shape(source, shapes, static)
    except (ValueError, KeyError) as error:
        raise KernelError(
            phrase(
                f"bijector {value.bijector!r} does not map values of shape ",
                mention_static(ShapeIndex(dimensions=source)),
                f": {error}",
            ),
            "qiec-bijector",
        ) from error
    if not context.converts_each(tuple(image), tuple(target)):
        raise KernelError(
            phrase(
                f"bijector {value.bijector!r} maps values of shape ",
                mention_static(ShapeIndex(dimensions=source)),
                " to shape ",
                mention_static(ShapeIndex(dimensions=tuple(image))),
                ", not the claimed ",
                mention_static(ShapeIndex(dimensions=target)),
            ),
            "qiec-bijector",
        )
    registry.validate_type(value.result_type)
    _check_static_variable_scope(value.result_type, context, subject="bijection type")
    return value.result_type


def _first_order_record(type_: TypeExpr) -> TypeExpr:
    """A kernel's record result as row elimination writes it.

    Parameters
    ----------
    type_ : TypeExpr
        A kernel's result type.

    Returns
    -------
    TypeExpr
        For a closed record, ``Unit`` for no field, the field's type for
        one, else the product of the fields' first-order types in label
        order; any other type unchanged.
    """
    if not isinstance(type_, RecordType) or not type_.row.closed:
        return type_
    fields = tuple(_first_order_record(field.type) for field in type_.row.fields)
    if not fields:
        return UNIT
    if len(fields) == 1:
        return fields[0]
    return product_type(*fields)


def infer_value(
    value: Value,
    registry: KernelRegistry,
    context: CheckContext = CheckContext(),
) -> TypeExpr:
    """Infer the type of a pure value term.

    Parameters
    ----------
    value : Value
        The value to check.
    registry : KernelRegistry
        Declarations the value's types are resolved against.
    context : CheckContext
        Bindings and evidence in scope. The default empty context suits a
        closed value.

    Returns
    -------
    TypeExpr
        The inferred type.

    Raises
    ------
    KernelError
        If a local is unbound or carries a type other than the one the
        term claims, if a literal's value does not inhabit its type, if
        a constructor is applied wrongly, if a let binds a value of a
        type other than its binder's or rebinds a name in scope, if
        equality evidence is forged or out of scope, or if an inferred
        type mentions a rigid variable that escapes its branch.
    """
    if isinstance(value, Var):
        actual = context.local_type(value.local.name)
        if actual is None:
            raise KernelError(f"unbound local {value.local.name!r}", "qiec-unbound")
        if actual != value.local.type:
            raise type_mismatch(
                phrase(
                    f"local {value.local.name!r} has type ",
                    mention_static(actual),
                    ", not ",
                    mention_static(value.local.type),
                ),
                "qiec-type",
                expected=value.local.type,
                actual=actual,
            )
        registry.validate_type(actual)
        _check_static_variable_scope(actual, context, subject="local type")
        return actual
    if isinstance(value, LiteralValue):
        registry.validate_type(value.type)
        _check_static_variable_scope(value.type, context, subject="literal type")
        _check_literal(value.value, value.type)
        return value.type
    if isinstance(value, AttachmentRef):
        registry.validate_type(value.type)
        _check_static_variable_scope(value.type, context, subject="attachment type")
        return value.type
    if isinstance(value, EvidenceValue):
        equality = check_evidence(value.evidence, context)
        registry.validate_type(equality)
        _check_static_variable_scope(equality, context, subject="equality evidence")
        return equality
    if isinstance(value, TransportValue):
        equality = check_evidence(value.evidence, context)
        registry.validate_type(equality)
        _check_static_variable_scope(equality, context, subject="transport equality")
        source = infer_value(value.value, registry, context)
        registry.validate_type(value.target_type)
        _check_static_variable_scope(
            value.target_type,
            context,
            subject="transport target",
        )
        if not context.converts(source, equality.left) or not context.converts(
            value.target_type, equality.right
        ):
            raise KernelError(
                "transport endpoints do not match value and target types", "qiec-type"
            )
        return value.target_type
    if isinstance(value, PrimitiveApplication):
        return _infer_primitive_application(value, registry, context)
    if isinstance(value, ConditionalValue):
        condition = infer_value(value.condition, registry, context)
        if not context.converts(condition, BOOL):
            raise KernelError(
                "conditional value requires a scalar Bool condition", "qiec-primitive"
            )
        then = infer_value(value.then, registry, context)
        otherwise = infer_value(value.otherwise, registry, context)
        if not context.converts(otherwise, then) or not context.converts(
            then, value.result_type
        ):
            raise KernelError(
                "conditional value branches must agree with its result type",
                "qiec-primitive",
            )
        return then
    if isinstance(value, DistributionValue):
        return _infer_distribution(value, registry, context)
    if isinstance(value, BijectorValue):
        return _infer_bijector(value, registry, context)
    if isinstance(value, ParameterName):
        if not value.owner or not value.member:
            raise KernelError(
                "a parameter name needs an owner and a member path", "qiec-value"
            )
        return STRING
    if isinstance(value, SiteValue):
        if not value.label:
            raise KernelError("a site label cannot be empty", "qiec-distribution")
        if not (
            isinstance(value.result_type, TypeApplication)
            and value.result_type.constructor == SITE_CONSTRUCTOR
            and len(value.result_type.arguments) == 1
        ):
            raise KernelError(
                phrase(
                    f"site {value.label!r} claims ",
                    mention_static(value.result_type),
                    ", not a Site",
                ),
                "qiec-distribution",
            )
        registry.validate_type(value.result_type)
        _check_static_variable_scope(value.result_type, context, subject="site type")
        return value.result_type
    if isinstance(value, LogDensity | LogMass):
        query = "log_prob" if isinstance(value, LogDensity) else "log_mass"
        sampleable = infer_value(value.sampleable, registry, context)
        element = sampled_element(sampleable)
        if element is None:
            raise KernelError(
                f"{query} takes a Sampleable, not {sampleable!r}",
                "qiec-distribution",
            )
        actual = (
            infer_value(value.value, registry, context)
            if isinstance(value, LogDensity)
            else element
        )
        if not context.converts(actual, element):
            raise KernelError(
                phrase(
                    "log_prob evaluates a distribution over ",
                    mention_static(element),
                    " at a value of type ",
                    mention_static(actual),
                ),
                "qiec-distribution",
            )
        if not value.batch:
            return LOG_WEIGHT
        from quivers.qiec._distribution_axes import distribution_axes

        if not (
            isinstance(value.sampleable, DistributionValue)
            and distribution_axes(value.sampleable, families=registry.distributions)[0]
            == value.batch
        ):
            raise KernelError(
                f"{query} keeps its weights apart over batch axes only for a "
                "construction plated over those axes",
                "qiec-distribution",
            )
        return tensor_type(LOG_WEIGHT, tuple(axis.size for axis in value.batch))
    if isinstance(value, Gather):
        return _infer_gather(value, registry, context)
    if isinstance(value, WeightSum):
        actual = infer_value(value.value, registry, context)
        shape = tensor_shape(actual)
        if not context.converts(actual, LOG_WEIGHT) and (
            shape is None or not context.converts(shape[0], LOG_WEIGHT)
        ):
            raise KernelError(
                phrase("a weight sum totals log weights, not ", mention_static(actual)),
                "qiec-distribution",
                operand=actual,
            )
        return LOG_WEIGHT
    if isinstance(value, SegmentSum):
        return _infer_segment_sum(value, registry, context)
    if isinstance(value, KernelMatrix):
        actual = infer_value(value.inputs, registry, context)
        shape = tensor_shape(actual)
        if shape is None or not context.converts(shape[0], REAL) or len(shape[1]) != 1:
            raise KernelError(
                phrase(
                    "a kernel matrix takes a Real tensor of rank 1, not ",
                    mention_static(actual),
                ),
                "qiec-distribution",
                operand=actual,
            )
        if value.kernel != "rbf":
            raise KernelError(
                f"unknown kernel {value.kernel!r}; the kernels are rbf",
                "qiec-distribution",
            )
        for role, hyperparameter in (
            ("length scale", value.length_scale),
            ("amplitude", value.amplitude),
        ):
            hyper = infer_value(hyperparameter, registry, context)
            if not context.converts(hyper, REAL):
                raise KernelError(
                    f"a kernel matrix's {role} is a Real, not {hyper!r}",
                    "qiec-distribution",
                )
            if isinstance(hyperparameter, LiteralValue) and not (
                isinstance(hyperparameter.value, int | float)
                and hyperparameter.value > 0
            ):
                raise KernelError(
                    f"a kernel matrix needs a positive {role}, not "
                    f"{hyperparameter.value!r}",
                    "qiec-distribution",
                )
        if value.jitter < 0:
            raise KernelError(
                "a kernel matrix needs a nonnegative jitter", "qiec-distribution"
            )
        expected = tensor_type(REAL, (shape[1][0], shape[1][0]))
        if not context.converts(value.result_type, expected):
            raise KernelError(
                phrase(
                    "kernel matrix has type ",
                    mention_static(expected),
                    ", not the claimed ",
                    mention_static(value.result_type),
                ),
                "qiec-distribution",
            )
        return expected
    if isinstance(value, AffineMap):
        return _infer_affine_map(value, registry, context)
    if isinstance(value, TableMap):
        return _infer_table_map(value, registry, context)
    if isinstance(value, DirectedTreeLogPartition):
        scores = tensor_shape(infer_value(value.scores, registry, context))
        root = infer_value(value.root, registry, context)
        mask = tensor_shape(infer_value(value.mask, registry, context))
        if (
            scores is None
            or not context.converts(scores[0], REAL)
            or len(axes := scores[1]) != 2
            or not context.converts(axes[0], axes[1])
            or isinstance(axes[0], IndexLiteral)
            and axes[0].value == 0
            or not context.converts(root, INT)
            or mask is None
            or not context.converts(mask[0], BOOL)
            or not context.converts_each(tuple(mask[1]), tuple(axes))
        ):
            raise KernelError(
                "directed_tree_log_partition requires nonempty square Real tensor "
                "scores, an Int root, and an equally shaped Bool tensor mask",
                "qiec-primitive",
            )
        return LOG_WEIGHT
    if isinstance(value, DppLogProb):
        features = tensor_shape(infer_value(value.features, registry, context))
        membership = tensor_shape(infer_value(value.membership, registry, context))
        if (
            features is None
            or not context.converts(features[0], REAL)
            or len(features[1]) != 2
            or membership is None
            or not context.converts(membership[0], BOOL)
            or not context.converts_each(tuple(membership[1]), tuple(features[1][:1]))
        ):
            raise KernelError(
                "dpp_log_prob requires Real[Fin n, Fin r] features and "
                "Bool[Fin n] membership with the same ground-set extent",
                "qiec-primitive",
            )
        return REAL
    if isinstance(value, Reduction):
        shape = tensor_shape(infer_value(value.value, registry, context))
        if shape is None:
            raise KernelError(
                f"a {value.operator} reduction takes a Tensor", "qiec-primitive"
            )
        element = shape[0]
        integral = value.operator in ("sum", "max", "min", "prod")
        # sums, means and products are field operations, so they are
        # defined on complex tensors; extrema and log-sum-exp need the
        # ordering that the complex field lacks.
        additive = value.operator in ("sum", "mean", "prod")
        if (
            not context.converts(element, REAL)
            and not (integral and context.converts(element, INT))
            and not (additive and context.converts(element, COMPLEX))
        ):
            raise KernelError(
                phrase(
                    f"a {value.operator} reduction takes a Real tensor"
                    + (" or an Int tensor" if integral else "")
                    + (" or a Complex tensor" if additive else ""),
                    ", not one of ",
                    mention_static(element),
                ),
                "qiec-primitive",
            )
        if value.operator == "projective_tree_partition" and (
            len(axes := shape[1]) != 2
            or not context.converts(axes[0], axes[1])
            or isinstance(axes[0], IndexLiteral)
            and axes[0].value == 0
        ):
            raise KernelError(
                "projective_tree_partition requires a nonempty square Real tensor",
                "qiec-primitive",
            )
        if not context.converts(value.result_type, element):
            raise KernelError(
                phrase(
                    "reduction has type ",
                    mention_static(element),
                    ", not the claimed ",
                    mention_static(value.result_type),
                ),
                "qiec-primitive",
            )
        return element
    if isinstance(value, Rowwise):
        actual = infer_value(value.value, registry, context)
        shape = tensor_shape(actual)
        if shape is None or not context.converts(shape[0], REAL):
            raise KernelError(
                phrase(
                    f"a {value.operator} takes a Real tensor, not ",
                    mention_static(actual),
                ),
                "qiec-primitive",
                operand=actual,
            )
        if not context.converts(value.result_type, actual):
            raise KernelError(
                phrase(
                    f"{value.operator} keeps its argument's type ",
                    mention_static(actual),
                    ", not the claimed ",
                    mention_static(value.result_type),
                ),
                "qiec-primitive",
            )
        return actual
    if isinstance(value, TensorKernel):
        operands = tuple(
            infer_value(argument, registry, context) for argument in value.arguments
        )
        for option in value.options:
            if not isinstance(option.value, bool | int | float | str):
                validate_static_argument(option.value)
                _check_static_variable_scope(
                    option.value, context, subject=f"{value.kernel} option"
                )
        try:
            derived = kernel_result_type(value.kernel, operands, value.options)
        except KernelTypeError as error:
            raise KernelError(
                error.message if error.phrase is None else error.phrase,
                error.code,
                expected=error.expected,
                actual=error.actual,
                operand=error.operand,
            ) from error
        registry.validate_type(value.result_type)
        # An axis-erased module is checked in the erased type system, whose
        # claims have forgotten the axis names and finite types a rule
        # still derives from erased operands: the sum a join of positional
        # axes ranges over, or the Fin s a position belongs to.
        layout = registry.layout
        actual = (
            derived if layout is None else Erasure(layout.over(registry)).erase(derived)
        )
        if context.converts(value.result_type, actual):
            return actual
        if context.converts(value.result_type, _first_order_record(actual)):
            # After row elimination a record result is the tuple of its
            # fields in label order, which the machines then hold.
            return value.result_type
        raise KernelError(
            phrase(
                f"{value.kernel} has type ",
                mention_static(actual),
                ", not the claimed ",
                mention_static(value.result_type),
            ),
            f"kernel:{value.kernel}:result",
        )
    if isinstance(value, Comprehension):
        if not context.converts(value.binder.type, INT):
            raise KernelError(
                "a comprehension's binder is an Int index", "qiec-primitive"
            )
        registry.validate_type(value.result_type)
        body = infer_value(value.body, registry, context.extend(value.binder))
        inner = tensor_shape(body)
        expected = (
            tensor_type(body, (value.extent,))
            if inner is None
            else tensor_type(inner[0], (value.extent, *inner[1]))
        )
        if not context.converts(value.result_type, expected):
            raise KernelError(
                phrase(
                    "comprehension has type ",
                    mention_static(expected),
                    ", not the claimed ",
                    mention_static(value.result_type),
                ),
                "qiec-primitive",
            )
        _check_static_variable_scope(expected, context, subject="comprehension type")
        return expected
    if isinstance(value, IndexFold | IndexScan):
        subject = "index fold" if isinstance(value, IndexFold) else "index scan"
        if len(value.binders) != 2 or not context.converts(value.binders[1].type, INT):
            raise KernelError(
                f"an {subject} binds an accumulator and an Int index",
                "qiec-primitive",
            )
        registry.validate_type(value.result_type)
        state = value.binders[0]
        initial = infer_value(value.initial, registry, context)
        body = infer_value(
            value.body, registry, context.extend(state).extend(value.binders[1])
        )
        for part, found in (("initial value", initial), ("step", body)):
            if not context.converts(found, state.type):
                raise type_mismatch(
                    phrase(
                        f"an {subject}'s {part} has type ",
                        mention_static(found),
                        ", and its accumulator ",
                        mention_static(state.type),
                    ),
                    "qiec-primitive",
                    expected=state.type,
                    actual=found,
                )
        expected = (
            state.type
            if isinstance(value, IndexFold)
            else _stacked_type(state.type, value.extent)
        )
        if not context.converts(value.result_type, expected):
            raise KernelError(
                phrase(
                    f"an {subject} has type ",
                    mention_static(expected),
                    ", not the claimed ",
                    mention_static(value.result_type),
                ),
                "qiec-primitive",
            )
        _check_static_variable_scope(expected, context, subject=f"{subject} type")
        return expected
    if isinstance(value, LetValue):
        if not value.bindings:
            raise KernelError("a let binds at least one value", "qiec-primitive")
        inner = context
        for binding in value.bindings:
            bound = infer_value(binding.value, registry, inner)
            if not inner.converts(bound, binding.binder.type):
                raise type_mismatch(
                    phrase(
                        f"let binds {binding.binder.name!r} at ",
                        mention_static(binding.binder.type),
                        " a value of type ",
                        mention_static(bound),
                    ),
                    "qiec-primitive",
                    expected=binding.binder.type,
                    actual=bound,
                )
            inner = inner.extend(binding.binder)
        body = infer_value(value.body, registry, inner)
        if not context.converts(value.result_type, body):
            raise KernelError(
                phrase(
                    "let has type ",
                    mention_static(body),
                    ", not the claimed ",
                    mention_static(value.result_type),
                ),
                "qiec-primitive",
            )
        _check_static_variable_scope(body, context, subject="let type")
        return body
    if isinstance(value, TupleValue):
        components = tuple(infer_value(item, registry, context) for item in value.items)
        expected = product_type(*components)
        if not context.converts(value.result_type, expected):
            raise KernelError(
                phrase(
                    "tuple has type ",
                    mention_static(expected),
                    ", not the claimed ",
                    mention_static(value.result_type),
                ),
                "qiec-primitive",
            )
        registry.validate_type(expected)
        _check_static_variable_scope(expected, context, subject="tuple type")
        return expected
    if isinstance(value, TensorValue):
        return _infer_tensor(value, registry, context)
    if isinstance(value, Projection):
        source = infer_value(value.value, registry, context)
        if not isinstance(source, TypeApplication):
            raise KernelError(
                phrase(
                    "projection from a value of non-product type ",
                    mention_static(source),
                ),
                "qiec-primitive",
            )
        record = None
        if not (
            source.constructor.name.startswith("Product")
            and _product_application(source)
        ):
            record = (
                registry._pure_records.get(source.constructor)
                if isinstance(value.value, Var) and not source.arguments
                else None
            )
            if record is None:
                raise KernelError(
                    phrase(
                        "projection from a value of non-product type ",
                        mention_static(source),
                    ),
                    "qiec-primitive",
                )
        width = len(source.arguments) if record is None else len(record.fields)
        if not 0 <= value.position < width:
            raise KernelError(
                f"projection position {value.position} is outside a product of "
                f"{width} components",
                "qiec-primitive",
            )
        component = (
            source.arguments[value.position]
            if record is None
            else record.fields[value.position].type
        )
        if not context.converts(value.result_type, component):
            raise KernelError(
                phrase(
                    f"projection {value.position} has type ",
                    mention_static(component),
                    ", not the claimed ",
                    mention_static(value.result_type),
                ),
                "qiec-primitive",
            )
        return component  # type: ignore[return-value]
    if isinstance(value, ConstructorValue):
        return _infer_constructor_tree(value, registry, context)
    if isinstance(
        value,
        RecordValue
        | FieldProjection
        | RecordRestriction
        | RecordConcat
        | RecordDefaults
        | VariantInjection
        | VariantEmbed
        | Lambda,
    ):
        return _infer_row_or_function_value(value, registry, context)
    if isinstance(value, HoleValue):
        registry.validate_type(value.type)
        _check_static_variable_scope(value.type, context, subject="hole type")
        observer = HOLE_OBSERVER.get()
        if observer is not None:
            observer(value, context)
        return value.type
    if isinstance(value, Ordinal):
        return _infer_ordinal(value, registry, context)
    if isinstance(value, FromOrdinal):
        return _infer_from_ordinal(value, registry, context)
    if isinstance(value, StaticElement):
        return _infer_static_element(value, registry, context)
    if isinstance(value, SumInjection):
        return _infer_sum_injection(value, registry, context)
    raise InternalInvariantError(f"unknown value term {value!r}")


def _summands(type_: TypeExpr, subject: str) -> tuple[TypeExpr, ...]:
    """The summand types of a positional sum.

    Parameters
    ----------
    type_ : TypeExpr
        The type that must be a sum.
    subject : str
        What has the type, named in any diagnostic.

    Returns
    -------
    tuple[TypeExpr, ...]
        The summands, in the written order.

    Raises
    ------
    KernelError
        If the type is not a positional sum of types.
    """
    summands = sum_summands(type_)
    if summands is None or not all(is_type(summand) for summand in summands):
        raise KernelError(
            phrase(
                f"{subject} has type ", mention_static(type_), ", not a sum `A + B`"
            ),
            "qiec-type",
        )
    return tuple(cast(TypeExpr, summand) for summand in summands)


def _infer_sum_injection(
    value: SumInjection, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Type an element of a positional sum built from one summand's element.

    Parameters
    ----------
    value : SumInjection
        The injection.
    registry : KernelRegistry
        Declarations types are resolved against.
    context : CheckContext
        Bindings in scope.

    Returns
    -------
    TypeExpr
        The sum.

    Raises
    ------
    KernelError
        If the result is not a sum, has no summand at the position, or the
        payload is not an element of that summand.
    """
    registry.validate_type(value.result_type)
    summands = _summands(value.result_type, "an injection")
    if not 0 <= value.position < len(summands):
        raise KernelError(
            phrase(
                mention_static(value.result_type),
                " has summands at positions 0 to "
                f"{len(summands) - 1}, not {value.position}",
            ),
            "qiec-type",
        )
    payload = infer_value(value.payload, registry, context)
    summand = summands[value.position]
    if not context.converts(payload, summand):
        raise type_mismatch(
            phrase(
                f"summand {value.position} of ",
                mention_static(value.result_type),
                " is ",
                mention_static(summand),
                ", not ",
                mention_static(payload),
            ),
            "qiec-type",
            expected=summand,
            actual=payload,
        )
    return value.result_type


def _infer_sum_case(
    computation: SumCase, registry: KernelRegistry, context: CheckContext
) -> ComputationType:
    """Type a case on the summand of an element of a positional sum.

    Parameters
    ----------
    computation : SumCase
        The case.
    registry : KernelRegistry
        Declarations types are resolved against.
    context : CheckContext
        Bindings in scope.

    Returns
    -------
    ComputationType
        The result type and the row its branches perform.

    Raises
    ------
    KernelError
        If the scrutinee is not a sum, the branches are not one per
        summand, a branch binds another type than its summand, or a
        branch returns another type than the case's.
    """
    scrutinee = infer_value(computation.scrutinee, registry, context)
    summands = _summands(scrutinee, "a case scrutinee")
    if len(computation.branches) != len(summands):
        raise KernelError(
            phrase(
                "a case on ",
                mention_static(scrutinee),
                " has one branch per summand, "
                f"{len(summands)}, not {len(computation.branches)}",
            ),
            "qiec-coverage",
        )
    registry.validate_type(computation.result_type)
    effects = EMPTY_ROW
    for position, (branch, summand) in enumerate(
        zip(computation.branches, summands, strict=True)
    ):
        if not context.converts(branch.binder.type, summand):
            raise type_mismatch(
                phrase(
                    f"summand {position} of ",
                    mention_static(scrutinee),
                    " is ",
                    mention_static(summand),
                    ", not ",
                    mention_static(branch.binder.type),
                ),
                "qiec-type",
                expected=branch.binder.type,
                actual=summand,
            )
        body = _infer_computation(branch.body, registry, context.extend(branch.binder))
        if not context.converts(body.result, computation.result_type):
            raise type_mismatch(
                phrase(
                    f"the branch of summand {position} returns ",
                    mention_static(body.result),
                    ", not ",
                    mention_static(computation.result_type),
                ),
                "qiec-type",
                expected=computation.result_type,
                actual=body.result,
            )
        effects = effects.union(body.effects)
    return _checked_computation_type(
        effects, computation.result_type, registry, context
    )


def _entrywise(type_: TypeExpr) -> tuple[TypeExpr, tuple[IndexTerm, ...] | None]:
    """A type as an entry type and the tensor dimensions around it.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...] | None]
        The element type and dimensions of a tensor type; the type itself
        and ``None`` otherwise.
    """
    shape = tensor_shape(type_)
    if shape is None:
        return type_, None
    return shape[0], tuple(shape[1])


def _finite_element(type_: TypeExpr, registry: KernelRegistry, role: str) -> None:
    """Require a type to be finite: its elements have positions.

    A type that reaches an abstract family is finite where the family is
    realized; its elements' positions are fixed there.

    Parameters
    ----------
    type_ : TypeExpr
        The element type.
    registry : KernelRegistry
        The declarations in scope.
    role : str
        The term the type belongs to, for the refusal.

    Raises
    ------
    KernelError
        If the type is not finite.
    """
    try:
        axis_size(type_, registry)
    except FiniteAxisError as error:
        raise KernelError(
            phrase(
                f"{role} takes an element of a finite type, and ",
                mention_static(type_),
                " is not one: ",
                error.message if error.phrase is None else error.phrase,
            ),
            error.code,
        ) from error


def _infer_ordinal(
    value: Ordinal, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Type the position of an element of a finite type.

    Parameters
    ----------
    value : Ordinal
        The term.
    registry : KernelRegistry
        The declarations in scope.
    context : CheckContext
        Bindings and branch givens in scope.

    Returns
    -------
    TypeExpr
        ``Int``, or the tensor of ``Int`` shaped like a tensor operand: the
        stated result type.

    Raises
    ------
    KernelError
        If the type is not finite, the operand is not an element of it or a
        tensor of them, or the stated result type is not the ``Int`` the
        operand's shape gives.
    """
    registry.validate_type(value.axis)
    _check_static_variable_scope(value.axis, context, subject="ordinal type")
    element, dimensions = _entrywise(infer_value(value.value, registry, context))
    if not context.converts(element, value.axis):
        raise type_mismatch(
            phrase(
                "the ordinal of a ",
                mention_static(value.axis),
                " is taken of a ",
                mention_static(element),
            ),
            "qiec-type",
            expected=value.axis,
            actual=element,
        )
    _finite_element(value.axis, registry, "the ordinal")
    expected = INT if dimensions is None else tensor_type(INT, dimensions)
    if not context.converts(value.result_type, expected):
        raise type_mismatch(
            phrase(
                "the ordinal of a ",
                mention_static(value.axis),
                " states the type ",
                mention_static(value.result_type),
                ", and its positions are a ",
                mention_static(expected),
            ),
            "qiec-type",
            expected=expected,
            actual=value.result_type,
        )
    return expected


def _infer_static_element(
    value: StaticElement, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Type the element of a finite index sort that a static term denotes.

    The term must be well formed and in scope, and of a finite index sort;
    the element is of that sort's type (`index_sort_type`), which the
    declarations in scope must know.

    Parameters
    ----------
    value : StaticElement
        The term.
    registry : KernelRegistry
        The declarations in scope.
    context : CheckContext
        Bindings and branch givens in scope.

    Returns
    -------
    TypeExpr
        The type of the sort's elements.

    Raises
    ------
    KernelError
        If the static term is ill formed or out of scope, is not of a
        finite index sort, or the stated type is not its sort's type.
    """
    registry.validate_static(value.index)
    _check_static_variable_scope(value.index, context, subject="reflected static term")
    sort = index_sort(value.index)
    if not isinstance(sort, UserIndexSort) or not finite_index_sort(sort):
        raise KernelError(
            phrase(
                "a static term read as a value is of a finite index sort, and ",
                mention_static(value.index),
                " is not",
            ),
            "qiec-index",
        )
    expected = index_sort_type(sort)
    if value.result_type != expected:
        raise type_mismatch(
            phrase(
                "the element ",
                mention_static(value.index),
                " denotes is of type ",
                mention_static(expected),
                ", not ",
                mention_static(value.result_type),
            ),
            "qiec-type",
            expected=expected,
            actual=value.result_type,
        )
    registry.validate_type(value.result_type)
    return value.result_type


def _infer_from_ordinal(
    value: FromOrdinal, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Type the element of a finite type at a position.

    The position is an ``Int``, checked when the term runs, or an element of
    ``Fin s`` for ``s`` the type's size, in range by its type. The element
    of a type that reaches an abstract family is typed in a program that
    checks generic code and is never run: each instance names its
    realization, whose elements are decoded there.

    Parameters
    ----------
    value : FromOrdinal
        The term.
    registry : KernelRegistry
        The declarations in scope.
    context : CheckContext
        Bindings and branch givens in scope.

    Returns
    -------
    TypeExpr
        The stated result type.

    Raises
    ------
    KernelError
        If the result is not a finite type or a tensor of one, or the
        operand is neither an ``Int`` nor an element of ``Fin s`` of the
        type's size, nor a tensor of either, of the result's shape.
    """
    registry.validate_type(value.result_type)
    _check_static_variable_scope(
        value.result_type, context, subject="from-ordinal type"
    )
    element, dimensions = _entrywise(value.result_type)
    _finite_element(element, registry, "a projection from a position")
    actual = infer_value(value.value, registry, context)
    position, held = _entrywise(actual)
    extent = fin_extent(position)
    in_range = extent is not None and multiply_indices(extent) == multiply_indices(
        axis_size(element, registry)
    )
    as_int = actual
    if in_range:
        as_int = INT if held is None else tensor_type(INT, held)
    expected = INT if dimensions is None else tensor_type(INT, dimensions)
    if not context.converts(as_int, expected):
        raise type_mismatch(
            phrase(
                "the position projected onto ",
                mention_static(element),
                " is a ",
                mention_static(actual),
                ", not a ",
                mention_static(expected),
                " or the element of Fin ",
                mention_static(axis_size(element, registry)),
                " of that shape",
            ),
            "qiec-type",
            expected=expected,
            actual=actual,
        )
    return value.result_type


def validate_outcome_key(
    type_: TypeExpr,
    registry: KernelRegistry,
    *,
    requirement: str = "deduction outcome keys require exact structural equality",
) -> None:
    """Require a type whose values `structural_equal` compares.

    Parameters
    ----------
    type_ : TypeExpr
        The checked result type of the key computation.
    registry : KernelRegistry
        The closed families and constructor declarations used by the type.
    requirement : str
        The exact equality requirement, used in diagnostics.

    Raises
    ------
    KernelError
        The type is outside those `outcome_key_types` admits.
    """
    outcome_key_types(type_, registry, requirement=requirement)


def outcome_key_types(
    type_: TypeExpr,
    registry: KernelRegistry,
    *,
    requirement: str = "deduction outcome keys require exact structural equality",
) -> tuple[TypeExpr, ...]:
    """The types equality visits in a discrete scalar or closed regular family.

    On this domain constructor values compare their nominal identities and
    their ordered fields recursively. Each admitted scalar representation
    has exact value equality, so the resulting equality is structural by
    induction on finite values. A family with parameters is read at its
    arguments: ``Option[Int]`` compares and ``Option[Real]`` does not. The
    visited set handles recursive families, and a family whose recursion
    applies it at ever new arguments has no finite set of field types to
    check, so it is refused.

    Parameters
    ----------
    type_ : TypeExpr
        The checked result type of the key computation.
    registry : KernelRegistry
        The closed families and constructor declarations used by the type.
    requirement : str
        The exact equality requirement, used in diagnostics.

    Returns
    -------
    tuple[TypeExpr, ...]
        The type and those of its values' parts, builtin scalars left out,
        each once.

    Raises
    ------
    KernelError
        The type or one of its fields lacks the supported structural equality,
        or a family's recursion never repeats a type.
    """
    families = {
        family.type_constructor: family for family in registry.families.values()
    }
    pending = [type_]
    visited: dict[TypeExpr, None] = {}
    regular = False
    while pending:
        current = pending.pop()
        if current in visited or current in (BOOL, INT, STRING, UNIT):
            continue
        visited[current] = None
        family = (
            families.get(current.constructor)
            if isinstance(current, TypeApplication)
            else None
        )
        if (
            family is None
            or not isinstance(current, TypeApplication)
            or not family.closed
            or family.indices
        ):
            raise KernelError(
                phrase(
                    f"{requirement}; ",
                    mention_static(current),
                    " is outside the supported key types",
                ),
                "qiec-type",
            )
        if family.parameters and not regular:
            irregular = RegularFamilies(
                registry.families, registry.constructors
            ).irregular(type_)
            if irregular is not None:
                raise KernelError(
                    f"{requirement}; the recursion of {irregular.name!r} applies "
                    "the family at arguments that never repeat, so its fields "
                    "have no finite set of types to compare",
                    "qiec-type",
                )
            regular = True
        for identity in family.constructors:
            constructor = registry.constructors.get(identity)
            if constructor is None or constructor.telescope:
                raise KernelError(
                    f"{requirement}; "
                    f"{family.name!r} must have ordinary closed constructors",
                    "qiec-type",
                )
            pending.extend(constructor_field_types(family, constructor, current))
    return tuple(visited)


def _infer_primitive_application(
    value: PrimitiveApplication, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Type a primitive applied to values, scalar or broadcast over tensors.

    Parameters
    ----------
    value : PrimitiveApplication
        The application.
    registry : KernelRegistry
        Declarations the arguments are checked against.
    context : CheckContext
        Bindings and branch givens in scope.

    Returns
    -------
    TypeExpr
        The primitive's result type, under the tensor axes its arguments
        agree on when any argument is a tensor of the parameter's type.

    Raises
    ------
    KernelError
        If the primitive is unknown or applied under another primitive's
        identity, the argument count is wrong, an argument converts
        neither to its parameter nor to a tensor of it, tensor arguments
        disagree in shape, or the claimed result type is not the
        primitive's.
    """
    signature = PRIMITIVES.get(value.name)
    if signature is None:
        raise KernelError(f"unknown primitive {value.name!r}", "qiec-primitive")
    if signature.id != value.primitive:
        raise KernelError(
            f"primitive {value.name!r} is applied under the identity of "
            "another primitive",
            "qiec-primitive",
        )
    if len(value.arguments) != len(signature.parameters):
        raise KernelError(
            f"primitive {value.name!r} takes {len(signature.parameters)} "
            f"argument(s), got {len(value.arguments)}",
            "qiec-primitive",
        )
    if value.name == "structural_equal":
        left, right = (
            infer_value(argument, registry, context) for argument in value.arguments
        )
        if not context.converts(left, right) or not isinstance(left, TypeApplication):
            raise KernelError(
                "structural equality requires two values of the same closed family",
                "qiec-primitive",
            )
        registry.family_for_type(left)
        validate_outcome_key(
            left,
            registry,
            requirement="structural equality requires exact discrete types",
        )
        if not context.converts(value.result_type, BOOL):
            raise KernelError("structural equality produces Bool", "qiec-primitive")
        return BOOL
    broadcast: tuple[IndexTerm, ...] | None = None
    for position, (argument, expected) in enumerate(
        zip(value.arguments, signature.parameters, strict=True)
    ):
        actual = infer_value(argument, registry, context)
        if context.converts(actual, expected):
            continue
        shape = tensor_shape(actual)
        if shape is None or not context.converts(shape[0], expected):
            raise KernelError(
                phrase(
                    f"argument {position} of primitive {value.name!r} has type ",
                    mention_static(actual),
                    "; the primitive takes ",
                    mention_static(expected),
                    " or a Tensor of it",
                ),
                "qiec-primitive",
                expected=expected,
                actual=actual,
            )
        if broadcast is not None and not context.converts_each(
            tuple(shape[1]), broadcast
        ):
            raise KernelError(
                f"primitive {value.name!r} is applied to tensors of shapes "
                f"{broadcast!r} and {tuple(shape[1])!r}, which do not agree",
                "qiec-primitive",
            )
        broadcast = tuple(shape[1])
    expected_result: TypeExpr = (
        signature.result
        if broadcast is None
        else tensor_type(signature.result, broadcast)
    )
    if not context.converts(value.result_type, expected_result):
        raise KernelError(
            phrase(
                f"primitive {value.name!r} produces ",
                mention_static(expected_result),
                ", not the claimed ",
                mention_static(value.result_type),
            ),
            "qiec-primitive",
        )
    return expected_result


def _constructor_check(
    value: ConstructorValue, registry: KernelRegistry, context: CheckContext
) -> Generator[Value, TypeExpr, TypeExpr]:
    """Check one constructor, requesting each field's inferred type in order.

    Parameters
    ----------
    value
        The constructor occurrence to check.
    registry
        The active type and constructor declarations.
    context
        The fixed scope of the constructor and its fields.

    Yields
    ------
    Value
        The next field to check, to be resumed with its inferred type.

    Returns
    -------
    TypeExpr
        The instantiated family type certified at this constructor.

    Raises
    ------
    KernelError
        If declarations, static arguments, fields or the result do not agree.
    """
    constructor = registry.constructor(value.constructor)
    family = registry.families[constructor.family]
    for argument in value.static_arguments:
        registry.validate_static(argument)
        _check_static_variable_scope(
            argument,
            context,
            subject="constructor static argument",
        )
    registry.validate_type(value.result_type)
    _check_static_variable_scope(
        value.result_type,
        context,
        subject="constructor result type",
    )
    parameter_count = len(family.parameters)
    local_count = len(constructor.telescope)
    if len(value.static_arguments) != parameter_count + local_count:
        raise KernelError(
            f"constructor {constructor.name!r} expects "
            f"{parameter_count + local_count} static arguments",
            "qiec-call-arity",
        )
    parameters = instantiate_telescope(
        family.parameters,
        value.static_arguments[:parameter_count],
    )
    locals_ = instantiate_telescope(
        constructor.telescope,
        value.static_arguments[parameter_count:],
    )
    substitution = _combine_substitutions(parameters, locals_)
    if len(value.fields) != len(constructor.fields):
        raise KernelError(
            f"constructor {constructor.name!r} expects {len(constructor.fields)} fields",
            "qiec-call-arity",
        )
    for field_value, field in zip(value.fields, constructor.fields, strict=True):
        actual = yield field_value
        expected = substitute_type(field.type, substitution)
        if not context.converts(actual, expected):
            raise type_mismatch(
                phrase(
                    f"field {field.name!r} has type ",
                    mention_static(actual),
                    ", expected ",
                    mention_static(expected),
                ),
                "qiec-type",
                expected=expected,
                actual=actual,
            )
    parameter_arguments = value.static_arguments[:parameter_count]
    result_indices = tuple(
        substitute_static(index, substitution) for index in constructor.result_indices
    )
    expected_result = TypeApplication(
        constructor=family.type_constructor,
        arguments=(*parameter_arguments, *result_indices),
    )
    if not context.converts(value.result_type, expected_result):
        raise type_mismatch(
            phrase(
                "constructor result is ",
                mention_static(value.result_type),
                ", expected ",
                mention_static(expected_result),
            ),
            "qiec-type",
            expected=expected_result,
            actual=value.result_type,
        )
    return expected_result


def _infer_constructor_tree(
    value: ConstructorValue, registry: KernelRegistry, context: CheckContext
) -> TypeExpr:
    """Check constructor fields without consuming a call frame at every node.

    Parameters
    ----------
    value
        The root constructor occurrence.
    registry
        The active declarations.
    context
        The scope of the value.

    Returns
    -------
    TypeExpr
        The type inferred for the root.

    Raises
    ------
    KernelError
        If any of the ordinary constructor or field checks fails.
    """
    parents: list[Generator[Value, TypeExpr, TypeExpr]] = []
    current = _constructor_check(value, registry, context)
    field_type: TypeExpr | None = None
    while True:
        try:
            field = next(current) if field_type is None else current.send(field_type)
        except StopIteration as checked:
            result = cast(TypeExpr, checked.value)
            if not parents:
                return result
            current = parents.pop()
            field_type = result
            continue
        if isinstance(field, ConstructorValue):
            parents.append(current)
            current = _constructor_check(field, registry, context)
            field_type = None
        else:
            field_type = infer_value(field, registry, context)


def check_request(
    request: EffectRequest,
    registry: KernelRegistry,
    context: CheckContext,
) -> tuple[EffectRef, TypeExpr]:
    """Check one effect request and report what performing it yields.

    Parameters
    ----------
    request : EffectRequest
        The request to check, naming an instance, an interface
        application, an operation, and the arguments it carries.
    registry : KernelRegistry
        Declarations the request is resolved against.
    context : CheckContext
        Scope the request is made in.

    Returns
    -------
    tuple[EffectRef, TypeExpr]
        The interface application the request performs, and the type
        resuming it supplies. The interface comes back because the caller
        needs it to build the row this request adds to.

    Raises
    ------
    KernelError
        If the operation is unknown, if the named interface does not own
        it, if the static or value arguments do not match the operation's
        signature, if the declared result type disagrees with the
        instantiated one, or if any part mentions a rigid variable out of
        scope.
    """
    registry.validate_static(request.effect)
    _check_static_variable_scope(request.effect, context, subject="request effect")
    for argument in request.static_arguments:
        registry.validate_static(argument)
        _check_static_variable_scope(
            argument,
            context,
            subject="request static argument",
        )
    registry.validate_type(request.result_type)
    _check_static_variable_scope(
        request.result_type,
        context,
        subject="request result type",
    )
    effect, operation_object = registry.operation(request.operation)
    if not effect.matches(request.effect):
        raise KernelError(
            "request effect interface does not own the operation", "qiec-unbound"
        )
    interface_substitution = instantiate_telescope(
        effect.telescope,
        request.effect.arguments,
    )
    argument_types, result_type = instantiate_operation(
        operation_object,
        request.static_arguments,
        interface_substitution,
    )
    if len(request.arguments) != len(argument_types):
        raise KernelError(
            f"operation {operation_object.name!r} expects {len(argument_types)} arguments",
            "qiec-call-arity",
        )
    for argument, expected in zip(request.arguments, argument_types, strict=True):
        actual = infer_value(argument, registry, context)
        if not context.converts(actual, expected):
            raise type_mismatch(
                phrase(
                    "operation argument has type ",
                    mention_static(actual),
                    ", expected ",
                    mention_static(expected),
                ),
                "qiec-type",
                expected=expected,
                actual=actual,
            )
    if not context.converts(request.result_type, result_type):
        raise type_mismatch(
            phrase(
                "request result is ",
                mention_static(request.result_type),
                ", expected ",
                mention_static(result_type),
            ),
            "qiec-type",
            expected=result_type,
            actual=request.result_type,
        )
    return request.effect, result_type


def infer_computation(
    computation: Computation,
    registry: KernelRegistry,
    context: CheckContext = CheckContext(),
) -> ComputationType:
    """Infer the result type and effect row of a computation.

    This is the kernel's entry point for checking effectful code. The
    row it returns is what remains unhandled: a `Handle` discharges its
    instance, so a fully handled computation comes back with the empty
    row.

    Parameters
    ----------
    computation : Computation
        The term to check.
    registry : KernelRegistry
        Declarations the term is resolved against.
    context : CheckContext
        Bindings and evidence in scope. The default empty context suits a
        closed computation.

    Returns
    -------
    ComputationType
        The result type paired with the effects still outstanding.

    Raises
    ------
    KernelError
        If two case branches share a static scope, if a request, value,
        or branch fails to check, if a handler's interface does not match
        the instance it discharges, if branch types or rows fail to
        unify, or if a rigid variable escapes the branch that introduced
        it.
    """
    # a hole observer learns of every hole the check meets, so a check
    # under one always runs; otherwise the result is a function of the
    # immutable term, registry, and context, and is remembered
    observed = HOLE_OBSERVER.get() is not None
    memo = None if observed else _INFERRED.get(registry)
    key = _memo_key(computation, context)
    if memo is not None:
        remembered = memo.get(key)
        if remembered is not None:
            return remembered
    static_scopes = _computation_static_scopes(computation)
    if len(set(static_scopes)) != len(static_scopes):
        raise KernelError(
            "case branch static scopes must be globally fresh", "qiec-malformed"
        )
    inferred = _infer_computation(computation, registry, context)
    if not observed:
        if memo is None:
            memo = _INFERRED.setdefault(registry, {})
        if len(memo) >= _INFERRED_LIMIT:
            del memo[next(iter(memo))]
        memo[key] = inferred
    return inferred


_INFERRED: weakref.WeakKeyDictionary[
    KernelRegistry, dict[tuple[Computation, CheckContext], ComputationType]
] = weakref.WeakKeyDictionary()
"""Successful checks of `infer_computation`, per registry.

Terms, registries, and contexts are immutable values, so a check that
succeeded once succeeds again with the same type; a run of an entry
checks its body on every call, and this is what makes the second call
free. A registry that is collected takes its entries with it, and a
changed module has a different registry and body, so it misses. Only
successes are kept: a failing check is repeated and raises again.
"""

_INFERRED_LIMIT = 4096
"""The most checks remembered per registry; the oldest goes first."""


def _memo_key(
    computation: Computation, context: CheckContext
) -> tuple[Computation, CheckContext]:
    """The key a check is remembered under: the term and its whole context.

    Parameters
    ----------
    computation : Computation
        The term checked.
    context : CheckContext
        The bindings and evidence it was checked in; the same term checks
        differently, or not at all, in another context.

    Returns
    -------
    tuple[Computation, CheckContext]
        The key.
    """
    return (computation, context)


def _infer_computation(
    computation: Computation,
    registry: KernelRegistry,
    context: CheckContext,
) -> ComputationType:
    """Infer a computation whose static scopes are known to be fresh.

    Parameters
    ----------
    computation : Computation
        The term to check.
    registry : KernelRegistry
        Declarations the term is resolved against.
    context : CheckContext
        Bindings and evidence in scope.

    Returns
    -------
    ComputationType
        The result type paired with the effects still outstanding.

    Raises
    ------
    KernelError
        As :func:`infer_computation`, except for the scope freshness it
        checks once at the root rather than at every subterm.
    """
    if isinstance(computation, Return):
        return _checked_computation_type(
            EMPTY_ROW,
            infer_value(computation.value, registry, context),
            registry,
            context,
        )
    if isinstance(computation, CallAddress):
        registry.computation(computation.callee)
        if computation.previous is not None and not context.converts(
            infer_value(computation.previous, registry, context), _CALL_ADDRESS
        ):
            raise KernelError(
                "a tail call address must replace a call address", "qiec-malformed"
            )
        return _checked_computation_type(EMPTY_ROW, _CALL_ADDRESS, registry, context)
    if isinstance(computation, InstanceAddress):
        return _checked_computation_type(
            EMPTY_ROW, _INSTANCE_ADDRESS, registry, context
        )
    if isinstance(computation, HandlerReturnAddress):
        handler = registry.handlers.get(computation.handler)
        if (
            handler is None
            or handler.implementation != "authored"
            or handler.return_clause is None
        ):
            raise KernelError(
                "a handler return address requires an authored return", "qiec-malformed"
            )
        return _checked_computation_type(EMPTY_ROW, _RETURN_ADDRESS, registry, context)
    if isinstance(computation, WithTraceAddresses):
        for address in computation.addresses:
            restored = infer_value(address, registry, context)
            if not any(
                context.converts(restored, kind)
                for kind in (_CALL_ADDRESS, _INSTANCE_ADDRESS, _RETURN_ADDRESS)
            ):
                raise KernelError(
                    "a restored address must be a trace address", "qiec-malformed"
                )
        if computation.previous is not None and (
            not isinstance(computation.body, Call)
            or not context.converts(
                infer_value(computation.previous, registry, context), _CALL_ADDRESS
            )
        ):
            raise KernelError(
                "a replaced call address requires a residual tail call",
                "qiec-malformed",
            )
        if computation.resumptions and not isinstance(computation.body, Call):
            raise KernelError(
                "restored shot paths require a residual call", "qiec-malformed"
            )
        if computation.clauses and not isinstance(computation.body, Call | Perform):
            raise KernelError(
                "restored clause paths require a residual call or request",
                "qiec-malformed",
            )
        if any(shot < 0 for shot in computation.resumptions):
            raise KernelError(
                "a restored shot ordinal cannot be negative", "qiec-malformed"
            )
        for address in computation.clauses:
            if isinstance(address, HandlerClauseAddress):
                for frame in address.captured:
                    if isinstance(frame, Var) and not any(
                        context.converts(infer_value(frame, registry, context), kind)
                        for kind in (_INSTANCE_ADDRESS, _RETURN_ADDRESS)
                    ):
                        raise KernelError(
                            "a captured scope must be an instance or handler return address",
                            "qiec-malformed",
                        )
            elif address.scope != _CLAUSE_SCOPE:
                raise KernelError("invalid restored clause address", "qiec-malformed")
        return _infer_computation(computation.body, registry, context)
    if isinstance(computation, Perform):
        effect, result = check_request(computation.request, registry, context)
        return _checked_computation_type(
            EffectRow(
                entries=(
                    RowEntry(instance=computation.request.instance, effect=effect),
                )
            ),
            result,
            registry,
            context,
        )
    if isinstance(computation, Bind):
        # A chain of binds is walked in a loop rather than by recursion on
        # the continuation, so a long straight-line body does not recurse
        # once per step; each first computation is still checked in the
        # context its binder extends.
        effects = EMPTY_ROW
        current: Computation = computation
        chain_context = context
        while isinstance(current, Bind):
            first = _infer_computation(current.first, registry, chain_context)
            _check_static_variable_scope(
                current.binder.type,
                chain_context,
                subject="bind type",
            )
            if not chain_context.converts(first.result, current.binder.type):
                raise type_mismatch(
                    phrase(
                        "bind expects ",
                        mention_static(current.binder.type),
                        ", got ",
                        mention_static(first.result),
                    ),
                    "qiec-type",
                    expected=current.binder.type,
                    actual=first.result,
                )
            effects = effects.union(first.effects)
            chain_context = chain_context.extend(current.binder)
            current = current.then
        then = _infer_computation(current, registry, chain_context)
        return _checked_computation_type(
            effects.union(then.effects),
            then.result,
            registry,
            context,
        )
    if isinstance(computation, If):
        condition = infer_value(computation.condition, registry, context)
        if not context.converts(condition, BOOL):
            raise KernelError(
                phrase(
                    "if condition has type ", mention_static(condition), ", not Bool"
                ),
                "qiec-primitive",
            )
        then = _infer_computation(computation.then, registry, context)
        otherwise = _infer_computation(computation.otherwise, registry, context)
        if not context.converts(otherwise.result, then.result):
            raise type_mismatch(
                phrase(
                    "if branches return ",
                    mention_static(then.result),
                    " and ",
                    mention_static(otherwise.result),
                    "; both must agree",
                ),
                "qiec-primitive",
                expected=then.result,
                actual=otherwise.result,
            )
        return _checked_computation_type(
            then.effects.union(otherwise.effects),
            then.result,
            registry,
            context,
        )
    if isinstance(computation, Case):
        scrutinee_type = infer_value(computation.scrutinee, registry, context)
        if not isinstance(scrutinee_type, TypeApplication):
            raise KernelError(
                "case scrutinee is not an indexed family application", "qiec-type"
            )
        family = registry.family_for_type(scrutinee_type)
        registry.validate_type(computation.motive.result_type)
        _check_static_variable_scope(
            computation.motive.result_type,
            context,
            subject="case motive",
        )
        if len(computation.motive.indices) != len(family.indices):
            raise KernelError(
                "case motive has the wrong number of index binders", "qiec-index"
            )
        for motive_index, family_index in zip(
            computation.motive.indices,
            family.indices,
            strict=True,
        ):
            same_index = (
                (
                    isinstance(motive_index, TypeBinder)
                    and isinstance(family_index, TypeBinder)
                    and motive_index.kind == family_index.kind
                )
                or (
                    isinstance(motive_index, IndexBinder)
                    and isinstance(family_index, IndexBinder)
                    and motive_index.sort == family_index.sort
                )
                or (
                    isinstance(motive_index, EffectBinder)
                    and isinstance(family_index, EffectBinder)
                )
            )
            if not same_index:
                raise KernelError("case motive index has the wrong sort", "qiec-index")

        constructors = tuple(
            registry.constructor(constructor) for constructor in family.constructors
        )
        assumptions = given_equations(context.givens)
        coverage = check_indexed_coverage(
            family,
            constructors,
            scrutinee_type,
            tuple(
                BranchPattern(constructor=branch.constructor)
                for branch in computation.branches
            ),
            assumptions,
            default=computation.otherwise is not None,
        )
        if computation.otherwise is not None and {
            branch.constructor for branch in computation.branches
        } >= set(family.constructors):
            raise KernelError(
                f"the default of a case over {family.name!r} covers no "
                "constructor, since a branch names each",
                "qiec-coverage",
            )
        if coverage.status is not CoverageStatus.COMPLETE:
            raise KernelError(
                f"case coverage is {coverage.status.value}; missing={coverage.missing!r}, "
                f"duplicates={coverage.duplicates!r}",
                "qiec-coverage",
            )

        parameter_count = len(family.parameters)
        actual_parameters = scrutinee_type.arguments[:parameter_count]
        actual_indices = scrutinee_type.arguments[parameter_count:]
        motive_at_scrutinee = instantiate_telescope(
            computation.motive.indices,
            actual_indices,
        )
        result_type = substitute_type(
            computation.motive.result_type,
            motive_at_scrutinee,
        )
        _check_static_variable_scope(
            result_type,
            context,
            subject="case result type",
        )

        branch_scopes = [branch.scope for branch in computation.branches]
        if len(set(branch_scopes)) != len(branch_scopes):
            raise KernelError(
                "case branches must have distinct static scopes", "qiec-malformed"
            )
        branch_rows: list[tuple[Reachability, EffectRow]] = []
        for branch in computation.branches:
            constructor = registry.constructor(branch.constructor)
            static_arguments = constructor_skolems(constructor, branch.scope)
            static_variables = tuple(
                identity
                for argument in static_arguments
                for identity in _static_variable_identities(argument)
            )
            branch_context = context.with_static_scope(
                branch.scope,
                static_variables,
            )
            if branch.static_arguments != static_arguments:
                raise KernelError(
                    f"branch {constructor.name!r} must use its canonical rigid skolems",
                    "qiec-malformed",
                )
            refinement = refine_branch(
                family,
                constructor,
                scrutinee_type,
                static_arguments,
                assumptions,
            )
            if refinement.reachability is Reachability.IMPOSSIBLE:
                continue

            parameter_substitution = instantiate_telescope(
                family.parameters,
                actual_parameters,
            )
            local_substitution = instantiate_telescope(
                constructor.telescope,
                static_arguments,
            )
            substitution = _combine_substitutions(
                parameter_substitution,
                local_substitution,
            )
            if len(branch.fields) != len(constructor.fields):
                raise KernelError(
                    f"branch {constructor.name!r} binds the wrong number of fields",
                    "qiec-pattern",
                )
            branch_context = branch_context.with_givens(refinement.givens)
            for local, field in zip(branch.fields, constructor.fields, strict=True):
                expected = substitute_type(field.type, substitution)
                if not branch_context.converts(local.type, expected):
                    raise type_mismatch(
                        phrase(
                            f"branch field {local.name!r} has type ",
                            mention_static(local.type),
                            ", expected ",
                            mention_static(expected),
                        ),
                        "qiec-type",
                        expected=expected,
                        actual=local.type,
                    )
                branch_context = branch_context.extend(local)
            body = _infer_computation(branch.body, registry, branch_context)
            for entry in body.effects.entries:
                _check_static_variable_scope(
                    entry.effect,
                    context,
                    subject="case branch effect row",
                )
            constructor_indices = tuple(
                substitute_static(index, substitution)
                for index in constructor.result_indices
            )
            motive_at_constructor = instantiate_telescope(
                computation.motive.indices,
                constructor_indices,
            )
            expected_result = substitute_type(
                computation.motive.result_type,
                motive_at_constructor,
            )
            if not branch_context.converts(body.result, expected_result):
                raise type_mismatch(
                    phrase(
                        f"branch {constructor.name!r} returns ",
                        mention_static(body.result),
                        f", expected {expected_result!r}",
                    ),
                    "qiec-type",
                    expected=expected_result,
                    actual=body.result,
                )
            branch_rows.append((refinement.reachability, body.effects))
        if computation.otherwise is not None:
            # The default is given no equation of a constructor's indices, so
            # it has the case's type at the scrutinee's own.
            default = _infer_computation(computation.otherwise, registry, context)
            if not context.converts(default.result, result_type):
                raise type_mismatch(
                    phrase(
                        "the default of a case returns ",
                        mention_static(default.result),
                        ", expected ",
                        mention_static(result_type),
                    ),
                    "qiec-type",
                    expected=result_type,
                    actual=default.result,
                )
            branch_rows.append(
                (
                    Reachability.REACHABLE
                    if coverage.missing
                    else Reachability.IMPOSSIBLE,
                    default.effects,
                )
            )
        return _checked_computation_type(
            join_branch_rows(tuple(branch_rows)),
            result_type,
            registry,
            context,
        )
    if isinstance(computation, Handle):
        return _infer_handled(computation, registry, context)
    if isinstance(computation, Call):
        return _infer_call(computation, registry, context)
    if isinstance(computation, ApplyPure):
        return _infer_pure_application(computation, registry, context)
    if isinstance(computation, NewInstance):
        return _infer_new_instance(computation, registry, context)
    if isinstance(computation, Mask):
        return _infer_mask(computation, registry, context)
    if isinstance(computation, Resume):
        return _infer_resume(computation, registry, context)
    if isinstance(computation, Apply | VariantCase | VariantSplit | LetRec):
        return _infer_row_or_function_computation(computation, registry, context)
    if isinstance(computation, SumCase):
        return _infer_sum_case(computation, registry, context)
    if isinstance(computation, Traverse):
        return _infer_traverse(computation, registry, context)
    if isinstance(computation, Loop):
        return _infer_loop(computation, registry, context)
    raise InternalInvariantError(f"unknown computation term {computation!r}")


def _infer_handled(
    computation: Handle, registry: KernelRegistry, context: CheckContext
) -> ComputationType:
    """Infer the type of handlers installed one directly inside another.

    The installations are followed in a loop, so how many there are is not
    bounded by the host's call depth.

    Parameters
    ----------
    computation : Handle
        The outermost installation.
    registry : KernelRegistry
        The registry the handlers are declared in.
    context : CheckContext
        The scope of the installations.

    Returns
    -------
    ComputationType
        What the outermost installation answers and performs.

    Raises
    ------
    KernelError
        If a handler does not fit its arguments, the computation it
        handles, or the instance it is installed at.
    """
    installed: list[
        tuple[Handle, HandlerDef, EffectRef, TypeExpr, TypeExpr, EffectRow]
    ] = []
    current: Computation = computation
    while isinstance(current, Handle):
        handle = current
        handler = registry.handler(handle.handler)
        if handle.instance in registry.elaborated:
            raise KernelError(
                phrase(
                    "instance ",
                    mention_entry(
                        RowEntry(instance=handle.instance, effect=handler.effect),
                        interface=False,
                    ),
                    " is elaborated by its higher-order elaborator, so it is not "
                    "handled",
                ).naming(registry.instance_names),
                "qiec-elaboration",
            )
        for argument in handle.static_arguments:
            registry.validate_static(argument)
            _check_static_variable_scope(
                argument,
                context,
                subject="handler static argument",
            )
        substitution = instantiate_telescope(
            handler.telescope,
            handle.static_arguments,
        )
        handled_effect = substitute_effect(handler.effect, substitution)
        input_type = substitute_type(handler.input_type, substitution)
        output_type = substitute_type(handler.output_type, substitution)
        introduced = substitute_row(handler.introduced, substitution)
        _check_handler_arguments(
            tuple(
                infer_value(argument, registry, context)
                for argument in handle.arguments
            ),
            tuple(
                substitute_type(parameter.type, substitution)
                for parameter in handler.parameters
            ),
            context,
            subject=f"handler {handler.name!r} is installed",
            code="qiec-handler",
        )
        installed.append(
            (handle, handler, handled_effect, input_type, output_type, introduced)
        )
        current = handle.computation
    inner = _infer_computation(current, registry, context)
    for (
        handle,
        handler,
        handled_effect,
        input_type,
        output_type,
        introduced,
    ) in reversed(installed):
        if not context.converts(inner.result, input_type):
            raise type_mismatch(
                phrase(
                    f"handler {handler.name!r} expects ",
                    mention_static(input_type),
                    ", got ",
                    mention_static(inner.result),
                ),
                "qiec-type",
                expected=input_type,
                actual=inner.result,
            )
        interface = inner.effects.lookup(handle.instance)
        if interface is None or not context.converts(interface, handled_effect):
            raise KernelError(
                f"handler {handler.name!r} does not match the lexical effect instance",
                "qiec-row",
            )
        residual = restore_tunneled(
            (
                inner.effects.without(handle.instance)
                if handler.total
                else inner.effects
            ),
            handle.instance,
        )
        inner = _checked_computation_type(
            residual.union(introduced), output_type, registry, context
        )
    return inner


def _stacked_type(element: TypeExpr, extent: IndexTerm) -> TypeExpr:
    """The type of a tensor of ``element`` values along a new leading axis.

    Parameters
    ----------
    element : TypeExpr
        The type of one entry.
    extent : IndexTerm
        The new axis's extent.

    Returns
    -------
    TypeExpr
        ``element[Fin extent]``, or, when ``element`` is itself a tensor,
        that tensor with ``extent`` prepended to its axes.
    """
    inner = tensor_shape(element)
    if inner is None:
        return tensor_type(element, (extent,))
    return tensor_type(inner[0], (extent, *inner[1]))


def _infer_loop(
    computation: Loop,
    registry: KernelRegistry,
    context: CheckContext,
) -> ComputationType:
    """Check a loop: its body once, at a symbolic index and state.

    The body is checked once with the state and an ``Int`` index in
    scope, whatever the extent, so the check does not grow with the
    extent. The body returns the next state, of the state's type; the
    loop returns the last state, or every state along a new leading axis
    when it collects them, and its effects are the body's.

    Parameters
    ----------
    computation : Loop
        The loop.
    registry : KernelRegistry
        Declarations in scope.
    context : CheckContext
        Bindings in scope.

    Returns
    -------
    ComputationType
        The loop's result and the body's effects.

    Raises
    ------
    KernelError
        If the binders are not a state and an ``Int`` index, the initial
        value or the body's result has another type than the state, or the
        claimed result type is not the state's (or the stacked states').
    """
    if len(computation.binders) != 2 or not context.converts(
        computation.binders[1].type, INT
    ):
        raise KernelError("a loop binds a state and an Int index", "qiec-primitive")
    if (computation.extent is None) == (computation.count is None):
        raise KernelError(
            "a loop's trip count is either its extent or its count, not both "
            "or neither",
            "qiec-primitive",
        )
    if computation.count is not None:
        count = infer_value(computation.count, registry, context)
        if not context.converts(count, INT):
            raise KernelError(
                phrase("a loop's count has type ", mention_static(count), ", not Int"),
                "qiec-primitive",
            )
        if computation.collect:
            raise KernelError(
                "a loop whose trip count is known only when it runs returns "
                "its final state; it does not collect its states",
                "qiec-primitive",
            )
    registry.validate_type(computation.result_type)
    state, index = computation.binders
    initial = infer_value(computation.initial, registry, context)
    if not context.converts(initial, state.type):
        raise type_mismatch(
            phrase(
                "a loop's initial value has type ",
                mention_static(initial),
                ", and its state ",
                mention_static(state.type),
            ),
            "qiec-primitive",
            expected=state.type,
            actual=initial,
        )
    body = _infer_computation(
        computation.body, registry, context.extend(state).extend(index)
    )
    if not context.converts(body.result, state.type):
        raise type_mismatch(
            phrase(
                "a loop's step returns ",
                mention_static(body.result),
                ", and its state has type ",
                mention_static(state.type),
            ),
            "qiec-primitive",
            expected=state.type,
            actual=body.result,
        )
    expected = (
        _stacked_type(state.type, computation.extent)
        if computation.collect and computation.extent is not None
        else state.type
    )
    if not context.converts(computation.result_type, expected):
        raise KernelError(
            phrase(
                "loop has type ",
                mention_static(expected),
                ", not the claimed ",
                mention_static(computation.result_type),
            ),
            "qiec-primitive",
        )
    _check_static_variable_scope(expected, context, subject="loop type")
    return _checked_computation_type(body.effects, expected, registry, context)


def _infer_traverse(
    computation: Traverse,
    registry: KernelRegistry,
    context: CheckContext,
) -> ComputationType:
    """Check a traversal: its body once, at a symbolic index.

    The body is checked once with the binder an ``Int`` in scope, whatever
    the extent, so the check does not grow with the extent. The result is
    the body's result type along a new leading axis of the extent, and
    the effects are the body's.

    Parameters
    ----------
    computation : Traverse
        The traversal.
    registry : KernelRegistry
        Declarations in scope.
    context : CheckContext
        Bindings in scope.

    Returns
    -------
    ComputationType
        The tensor of results and the body's effects.

    Raises
    ------
    KernelError
        If the binder is not an ``Int``, the extent is not a nat index
        term in scope, or the claimed result type is not the body's result
        along the extent.
    """
    if not context.converts(computation.binder.type, INT):
        raise KernelError("a traversal's binder is an Int index", "qiec-primitive")
    registry.validate_type(computation.result_type)
    body = _infer_computation(
        computation.body, registry, context.extend(computation.binder)
    )
    inner = tensor_shape(body.result)
    expected = (
        tensor_type(body.result, (computation.extent,))
        if inner is None
        else tensor_type(inner[0], (computation.extent, *inner[1]))
    )
    if not context.converts(computation.result_type, expected):
        raise KernelError(
            phrase(
                "traversal has type ",
                mention_static(expected),
                ", not the claimed ",
                mention_static(computation.result_type),
            ),
            "qiec-primitive",
        )
    _check_static_variable_scope(expected, context, subject="traversal type")
    return _checked_computation_type(body.effects, expected, registry, context)


def _check_handler_arguments(
    actual: tuple[TypeExpr, ...],
    expected: tuple[TypeExpr, ...],
    context: CheckContext,
    *,
    subject: str,
    code: str,
) -> None:
    """Check the values a handler's parameters are given.

    Parameters
    ----------
    actual : tuple[TypeExpr, ...]
        The types of the values given.
    expected : tuple[TypeExpr, ...]
        The types of the handler's parameters.
    context : CheckContext
        The scope the values are given in, whose branch givens decide
        conversion.
    subject : str
        What gives the values, as a clause the message completes.
    code : str
        The diagnostic code of a mismatch.

    Raises
    ------
    KernelError
        If the counts differ, or a value has another type than its
        parameter.
    """
    if len(actual) != len(expected):
        raise KernelError(
            f"{subject} with {len(actual)} parameter value(s); the handler "
            f"declares {len(expected)}",
            code,
        )
    for position, (given, declared) in enumerate(zip(actual, expected, strict=True)):
        if not context.converts(given, declared):
            raise type_mismatch(
                phrase(
                    f"{subject} with parameter {position} of type ",
                    mention_static(given),
                    ", not the declared ",
                    mention_static(declared),
                ),
                code,
                expected=declared,
                actual=given,
            )


def _infer_resume(
    resumption: Resume,
    registry: KernelRegistry,
    context: CheckContext,
) -> ComputationType:
    """Check an invocation of the enclosing clause's continuation.

    Parameters
    ----------
    resumption : Resume
        The invocation to check.
    registry : KernelRegistry
        Registry the carried value is checked against.
    context : CheckContext
        Scope the invocation occurs in, which carries the continuation
        when there is one.

    Returns
    -------
    ComputationType
        The clause's answer type and the row resuming performs.

    Raises
    ------
    KernelError
        If there is no continuation in scope, which is `resume` written
        outside a handler clause body, if the value carried does not
        have the type the resumed operation returns, or if the parameter
        values it carries do not match the handler's parameters.
    """
    available = context.resumption
    if available is None:
        raise KernelError(
            "resume outside a handler clause body: there is no continuation "
            "to invoke here",
            "qiec-resumption",
        )
    actual = infer_value(resumption.value, registry, context)
    if not context.converts(actual, available.result):
        raise KernelError(
            phrase(
                "resume carries ",
                mention_static(actual),
                " but the operation it resumes supplies ",
                mention_static(available.result),
            ),
            "qiec-resumption",
            expected=available.result,
            actual=actual,
        )
    _check_handler_arguments(
        tuple(
            infer_value(argument, registry, context)
            for argument in resumption.arguments
        ),
        tuple(parameter.type for parameter in available.parameters),
        context,
        subject="resume continues",
        code="qiec-resumption",
    )
    return _checked_computation_type(
        available.effects,
        available.answer,
        registry,
        context,
    )


def _unmapped_hint(expected: TypeExpr, actual: TypeExpr) -> tuple[str | Mention, ...]:
    """Advice for a tensor passed where its entries are expected.

    A computation's parameter keeps the type it declares: a call does
    not map a computation over the leading axes of a tensor argument.

    Parameters
    ----------
    expected : TypeExpr
        The parameter's type.
    actual : TypeExpr
        The argument's type.

    Returns
    -------
    tuple[str | Mention, ...]
        The pieces of a clause saying to declare the parameter as the
        tensor and map over it inside the computation, when ``actual`` is
        a tensor whose entries (or trailing slices) have type
        ``expected``; else empty.
    """
    split = tensor_shape(actual)
    if split is None:
        return ()
    element, dimensions = split
    inner = tensor_shape(expected)
    if inner is None:
        matches = element == expected
    else:
        matches = inner[0] == element and (
            len(inner[1]) < len(dimensions)
            and dimensions[len(dimensions) - len(inner[1]) :] == inner[1]
        )
    if not matches:
        return ()
    return (
        "; a call does not map a computation over a tensor's entries: "
        "declare the parameter as ",
        mention_static(actual),
        " and `map` over it inside the computation",
    )


def _infer_pure_application(
    term: ApplyPure, registry: KernelRegistry, context: CheckContext
) -> ComputationType:
    """Check a lexical pure application against its exact named body.

    Parameters
    ----------
    term : ApplyPure
        The application and its explicit operands.
    registry : KernelRegistry
        The resolved signatures and bodies.
    context : CheckContext
        The lexical scope of the operands.

    Returns
    -------
    ComputationType
        The declared result under the empty row.

    Raises
    ------
    KernelError
        If the actual definition does not qualify or any operand or result
        disagrees with its resolved signature.
    """
    signature = registry.computation(term.callee)
    body = registry.computation_bodies.get(term.callee)
    records = registry._pure_records
    if (
        signature.telescope
        or signature.effects != EMPTY_ROW
        or body is None
        or not all(
            _pure_type(item, records)
            for item in (*signature.parameters, signature.result)
        )
        or (
            registry._inert_bodies.get(term.callee) is not body
            and not _address_inert(body, records)
        )
    ):
        raise KernelError(
            f"pure application needs an address-inert definition of {signature.name!r}",
            "qiec-pure-application",
        )
    registry._inert_bodies[term.callee] = body
    _check_handler_arguments(
        tuple(infer_value(item, registry, context) for item in term.arguments),
        signature.parameters,
        context,
        subject=f"pure application of {signature.name!r}",
        code="qiec-pure-application",
    )
    if not context.converts(term.result_type, signature.result):
        raise KernelError(
            f"pure application of {signature.name!r} has the wrong recorded result",
            "qiec-pure-application",
        )
    return _checked_computation_type(EMPTY_ROW, signature.result, registry, context)


def _infer_call(
    call: Call,
    registry: KernelRegistry,
    context: CheckContext,
) -> ComputationType:
    """Check one call against the callee's registered signature.

    The callee is resolved by identity, not by name, so a rename recorded
    in a migration keeps calls resolving while two like-named
    declarations in different modules stay apart.

    Parameters
    ----------
    call : Call
        The call to check.
    registry : KernelRegistry
        Registry holding the callee's signature.
    context : CheckContext
        Scope the call is made in.

    Returns
    -------
    ComputationType
        The callee's result type and row, instantiated at this call's
        static arguments. The caller unions that row into its own, which
        is what propagates a callee's effects outward.

    Raises
    ------
    KernelError
        If the callee is unregistered, if the static or value arity is
        wrong, if a static argument is ill-kinded, if an argument's type
        does not match the instantiated parameter type, if the call's
        recorded result type or row disagrees with the instantiated
        signature, or if any part mentions a rigid variable out of scope.
    """
    signature = registry.computation(call.callee)
    for argument in call.static_arguments:
        registry.validate_static(argument)
        _check_static_variable_scope(argument, context, subject="call static argument")
    if len(call.static_arguments) != len(signature.telescope):
        raise KernelError(
            phrase(
                "call to ",
                mention_name(signature.name, quoted=True),
                f" supplies {len(call.static_arguments)} static argument(s); the "
                f"declaration binds {len(signature.telescope)}",
            ),
            "qiec-call-arity",
        )
    substitution = instantiate_telescope(signature.telescope, call.static_arguments)
    if len(call.arguments) != len(signature.parameters):
        raise KernelError(
            phrase(
                "call to ",
                mention_name(signature.name, quoted=True),
                f" supplies {len(call.arguments)} argument(s); the declaration "
                f"takes {len(signature.parameters)}",
            ),
            "qiec-call-arity",
        )
    for predicate in signature.predicates:
        instantiated = substitute_predicate(predicate, substitution)
        if not context.entails_row(instantiated):
            raise KernelError(
                phrase(
                    "call to ",
                    mention_name(signature.name, quoted=True),
                    f" needs {render_predicate(instantiated)}, which does not hold "
                    "at its static arguments",
                ),
                "qiec-row",
            )
    actual_arguments = tuple(
        infer_value(argument, registry, context) for argument in call.arguments
    )
    substitution = substitution.with_(
        effect_rows=match_function_rows(
            tuple(
                substitute_type(declared, substitution)
                for declared in signature.parameters
            ),
            actual_arguments,
        )
    )
    for position, (actual, declared) in enumerate(
        zip(actual_arguments, signature.parameters, strict=True)
    ):
        expected = substitute_type(declared, substitution)
        if not context.converts(actual, expected):
            raise type_mismatch(
                phrase(
                    "call to ",
                    mention_name(signature.name, quoted=True),
                    f" argument {position}: expected ",
                    mention_static(expected),
                    ", got ",
                    mention_static(actual),
                    *_unmapped_hint(expected, actual),
                    *permuted_axes_note(actual, expected),
                ),
                "qiec-call",
                expected=expected,
                actual=actual,
                argument=(call.callee, position),
            )
    result = substitute_type(signature.result, substitution)
    effects = substitute_row(signature.effects, substitution)
    # The call records what it expects, and the signature says what it
    # gets. Comparing them here means a stale call site is a checker
    # error rather than a silently wrong type flowing onward.
    if not context.converts(call.result_type, result):
        raise type_mismatch(
            phrase(
                "call to ",
                mention_name(signature.name, quoted=True),
                " records result ",
                mention_static(call.result_type),
                " but the instantiated signature gives ",
                mention_static(result),
            ),
            "qiec-call",
            expected=result,
            actual=call.result_type,
        )
    if not context.row_converts(call.effects, effects):
        raise KernelError(
            phrase(
                "call to ",
                mention_name(signature.name, quoted=True),
                " records row ",
                mention_row(call.effects, registry.instance_names),
                " but the instantiated signature gives ",
                mention_row(effects, registry.instance_names),
            ),
            "qiec-call",
        )
    return _checked_computation_type(effects, result, registry, context)


def _infer_new_instance(
    allocation: NewInstance,
    registry: KernelRegistry,
    context: CheckContext,
) -> ComputationType:
    """Check a scoped allocation and confirm the instance does not escape.

    Parameters
    ----------
    allocation : NewInstance
        The allocation to check.
    registry : KernelRegistry
        Registry the interface is resolved against.
    context : CheckContext
        Scope the allocation occurs in.

    Returns
    -------
    ComputationType
        The body's type with the allocated instance discharged from its
        row. The instance exists only inside the body, so a row still
        mentioning it outside would name something no handler can reach.

    Raises
    ------
    KernelError
        If the interface application is unknown or ill-formed, or if the
        allocated instance survives in the body's residual row, which is
        the escape this rule exists to reject.
    """
    registry.validate_static(allocation.effect)
    allocated = RowEntry(instance=allocation.instance, effect=allocation.effect)
    definition = registry.effects.get(allocation.effect.id)
    if definition is None or not definition.matches(allocation.effect):
        raise KernelError(
            phrase(
                "unknown effect interface for local instance ",
                mention_entry(allocated, interface=False),
            ).naming(registry.instance_names),
            "qiec-unbound",
        )
    inner = _infer_computation(allocation.body, registry, context)
    if inner.effects.contains(allocation.instance):
        raise KernelError(
            phrase(
                "local instance ",
                mention_entry(allocated, interface=False),
                " escapes its scope: the body still performs it, so nothing "
                "outside can discharge it",
            ).naming(registry.instance_names),
            "qiec-instance-escape",
        )
    return _checked_computation_type(
        inner.effects,
        inner.result,
        registry,
        context,
    )


def _infer_mask(
    mask: Mask,
    registry: KernelRegistry,
    context: CheckContext,
) -> ComputationType:
    """Check a mask: its body's requests to the instance tunnel outward.

    Parameters
    ----------
    mask : Mask
        The mask to check.
    registry : KernelRegistry
        Registry the body is resolved against.
    context : CheckContext
        Scope the mask occurs in.

    Returns
    -------
    ComputationType
        The body's type, with its explicit requests to the instance
        recorded under `tunneled_instance`, so the handler they skip does
        not discharge them and restores them for the next one out. A
        request that reaches the instance through an open tail stays in
        the tail.

    Raises
    ------
    KernelError
        If the body does not check.
    """
    inner = _infer_computation(mask.body, registry, context)
    effect = inner.effects.lookup(mask.instance)
    if effect is None:
        return inner
    tunneled = inner.effects.without(mask.instance).add(
        RowEntry(instance=tunneled_instance(mask.instance), effect=effect)
    )
    return _checked_computation_type(tunneled, inner.result, registry, context)


def _predicate_rows(predicate: RowPredicate) -> tuple[TypeRow, ...]:
    """The rows a row predicate relates.

    Parameters
    ----------
    predicate : RowPredicate
        The predicate.

    Returns
    -------
    tuple[TypeRow, ...]
        Its rows, in field order.
    """
    if isinstance(predicate, RowContainment):
        return (predicate.smaller, predicate.larger)
    if isinstance(predicate, RowOptional):
        return (predicate.optional, predicate.larger)
    return (predicate.left, predicate.right, predicate.result)


def _record_row(type_: TypeExpr, subject: str) -> TypeRow:
    """The row of a record type.

    Parameters
    ----------
    type_ : TypeExpr
        A type that must be a record type.
    subject : str
        What has the type, for the diagnostic.

    Returns
    -------
    TypeRow
        Its row.

    Raises
    ------
    KernelError
        If the type is not a record type.
    """
    if not isinstance(type_, RecordType):
        raise KernelError(
            phrase(
                f"{subject} has type ", mention_static(type_), ", not a record type"
            ),
            "qiec-row",
        )
    return type_.row


def _variant_row(type_: TypeExpr, subject: str) -> TypeRow:
    """The row of a variant type.

    Parameters
    ----------
    type_ : TypeExpr
        A type that must be a variant type.
    subject : str
        What has the type, for the diagnostic.

    Returns
    -------
    TypeRow
        Its row.

    Raises
    ------
    KernelError
        If the type is not a variant type.
    """
    if not isinstance(type_, VariantType):
        raise KernelError(
            phrase(
                f"{subject} has type ", mention_static(type_), ", not a variant type"
            ),
            "qiec-row",
        )
    return type_.row


def _require_entailed(
    predicate: RowPredicate, context: CheckContext, subject: str
) -> None:
    """Require the predicates in scope to entail one predicate.

    Parameters
    ----------
    predicate : RowPredicate
        The predicate an operation needs.
    context : CheckContext
        The scope, whose row theory is consulted.
    subject : str
        The operation, for the diagnostic.

    Raises
    ------
    KernelError
        If the predicate is not entailed. A combination of two rows that
        share explicit labels names those labels.
    """
    if context.entails_row(predicate):
        return
    if isinstance(predicate, RowCombination):
        shared = sorted(set(predicate.left.labels) & set(predicate.right.labels))
        if shared:
            raise KernelError(
                f"{subject} combines rows that both have the label(s) "
                f"{', '.join(shared)}: {render_type_row(predicate.left)} and "
                f"{render_type_row(predicate.right)}",
                "qiec-row-overlap",
            )
    raise KernelError(
        f"{subject} needs {render_predicate(predicate)}, which the row "
        "predicates in scope do not entail",
        "qiec-row",
    )


def _row_conforms(
    actual: EffectRow, declared: EffectRow, context: CheckContext
) -> bool:
    """Whether a body's row fits a function type's row.

    Parameters
    ----------
    actual : EffectRow
        The row the body performs.
    declared : EffectRow
        The row the function type allows.
    context : CheckContext
        The scope of the function, whose branch givens decide whether an
        entry's interface converts to the declared one.

    Returns
    -------
    bool
        True when every instance the body performs is an entry of the
        declared row at the same interface or may stand in its tail, and
        an open body row has the declared row's tail.
    """
    declared_entries = {entry.instance: entry.effect for entry in declared.entries}
    for entry in actual.entries:
        expected = declared_entries.get(entry.instance)
        if expected is not None:
            if not context.converts(entry.effect, expected):
                return False
            continue
        if declared.tail is None or declared.tail.proves_lacks(entry.instance):
            return False
    if actual.tail is None:
        return True
    return declared.tail is not None and actual.tail.identity == declared.tail.identity


def _infer_lambda(
    function: Lambda, registry: KernelRegistry, context: CheckContext
) -> FunctionType:
    """Check a function value against its stated function type.

    Parameters
    ----------
    function : Lambda
        The function.
    registry : KernelRegistry
        Declarations the body resolves against.
    context : CheckContext
        Scope the function captures.

    Returns
    -------
    FunctionType
        The stated type.

    Raises
    ------
    KernelError
        If the stated type is not a function type, its parameter type is
        not the parameter's, the body returns another type, or the body
        performs an instance the type's row does not allow.
    """
    type_ = function.result_type
    if not isinstance(type_, FunctionType):
        raise KernelError(
            phrase(
                f"function {function.name!r} has non-function type ",
                mention_static(type_),
            ),
            "qiec-function",
        )
    registry.validate_type(type_)
    _check_static_variable_scope(type_, context, subject="function type")
    if not context.converts(function.parameter.type, type_.parameter):
        raise type_mismatch(
            phrase(
                f"function {function.name!r} binds ",
                mention_static(function.parameter.type),
                " where its type takes ",
                mention_static(type_.parameter),
            ),
            "qiec-function",
            expected=type_.parameter,
            actual=function.parameter.type,
        )
    # A resumption is not a value: a function built in a handler clause
    # cannot capture the clause's continuation.
    inner = context.extend(function.parameter).with_(resumption=None)
    body = _infer_computation(function.body, registry, inner)
    if not inner.converts(body.result, type_.result):
        raise type_mismatch(
            phrase(
                f"function {function.name!r} returns ",
                mention_static(body.result),
                ", not ",
                mention_static(type_.result),
            ),
            "qiec-function",
            expected=type_.result,
            actual=body.result,
        )
    if not _row_conforms(body.effects, type_.effects, inner):
        # Two distinct row variables of one name read apart.
        performed, allowed = mention_rows(
            (body.effects, type_.effects), registry.instance_names
        )
        raise KernelError(
            phrase(
                f"function {function.name!r} performs ",
                performed,
                ", which its type's row ",
                allowed,
                " does not allow",
            ),
            "qiec-function",
        )
    return type_


def _infer_row_or_function_value(
    value: RecordValue
    | FieldProjection
    | RecordRestriction
    | RecordConcat
    | RecordDefaults
    | VariantInjection
    | VariantEmbed
    | Lambda,
    registry: KernelRegistry,
    context: CheckContext,
) -> TypeExpr:
    """Infer a record, variant, or function value.

    Parameters
    ----------
    value : RecordValue or FieldProjection or RecordRestriction or RecordConcat or RecordDefaults or VariantInjection or VariantEmbed or Lambda
        The value.
    registry : KernelRegistry
        Declarations types are resolved against.
    context : CheckContext
        Bindings and row predicates in scope.

    Returns
    -------
    TypeExpr
        The value's type.

    Raises
    ------
    KernelError
        If an operand has the wrong kind of type, a stated type disagrees
        with the inferred one, or the row predicates in scope do not
        entail the containment or combination the operation needs. A
        concatenation of rows sharing a label names the label.
    """
    if isinstance(value, Lambda):
        return _infer_lambda(value, registry, context)
    registry.validate_type(value.result_type)
    _check_static_variable_scope(value.result_type, context, subject="row value type")
    if isinstance(value, RecordValue):
        row = _record_row(value.result_type, "a record value")
        if not row.closed or row.labels != tuple(field.label for field in value.fields):
            raise KernelError(
                phrase(
                    f"a record value with labels {[field.label for field in value.fields]} "
                    "cannot have type ",
                    mention_static(value.result_type),
                ),
                "qiec-row",
            )
        for field in value.fields:
            actual = infer_value(field.value, registry, context)
            declared = row.lookup(field.label)
            if declared is None or not context.converts(actual, declared):
                raise type_mismatch(
                    phrase(
                        f"field {field.label!r} has type ",
                        mention_static(actual),
                        ", not ",
                        mention_static(cast(TypeExpr, row.lookup(field.label))),
                    ),
                    "qiec-row",
                    expected=cast(TypeExpr, declared),
                    actual=actual,
                )
        return value.result_type
    if isinstance(value, FieldProjection):
        source = _record_row(
            infer_value(value.record, registry, context), "a projected value"
        )
        wanted = TypeRow(fields=(RowField(label=value.label, type=value.result_type),))
        if source.lookup(value.label) is None and source.tail is None:
            raise KernelError(
                phrase(
                    "a record of type ",
                    mention_static(RecordType(row=source)),
                    f" has no field {value.label!r}",
                ),
                "qiec-row",
            )
        _require_entailed(
            RowContainment(smaller=wanted, larger=source),
            context,
            f"projection of field {value.label!r}",
        )
        return value.result_type
    if isinstance(value, RecordRestriction):
        source = _record_row(
            infer_value(value.record, registry, context), "a restricted value"
        )
        kept = _record_row(value.result_type, "a restriction")
        _require_entailed(
            RowContainment(smaller=kept, larger=source), context, "a restriction"
        )
        return value.result_type
    if isinstance(value, RecordDefaults):
        source = _record_row(
            infer_value(value.record, registry, context), "a defaulted value"
        )
        defaults = _record_row(
            infer_value(value.defaults, registry, context), "the defaults"
        )
        result = _record_row(value.result_type, "a defaulted record")
        if not defaults.closed or not result.closed:
            raise KernelError(
                "a record completed with defaults has closed defaults and a "
                f"closed result, not {render_type_row(defaults)} and "
                f"{render_type_row(result)}",
                "qiec-row",
            )
        for field in defaults.fields:
            declared = result.lookup(field.label)
            if declared is None or not context.converts(field.type, declared):
                raise KernelError(
                    phrase(
                        f"the default {field.label!r} : ",
                        mention_static(field.type),
                        " is not a field of ",
                        mention_static(value.result_type),
                    ),
                    "qiec-row",
                )
        required = TypeRow(
            fields=tuple(
                field for field in result.fields if field.label not in defaults.labels
            )
        )
        _require_entailed(
            RowContainment(smaller=required, larger=source),
            context,
            "a record completed with defaults",
        )
        _require_entailed(
            RowOptional(optional=defaults, larger=source),
            context,
            "a record completed with defaults",
        )
        return value.result_type
    if isinstance(value, RecordConcat):
        left = _record_row(
            infer_value(value.left, registry, context), "a concatenated value"
        )
        right = _record_row(
            infer_value(value.right, registry, context), "a concatenated value"
        )
        result = _record_row(value.result_type, "a concatenation")
        _require_entailed(
            RowCombination(left=left, right=right, result=result),
            context,
            "a record concatenation",
        )
        return value.result_type
    if isinstance(value, VariantInjection):
        target = _variant_row(value.result_type, "an injection")
        payload = infer_value(value.payload, registry, context)
        if target.lookup(value.label) is None and target.tail is None:
            raise KernelError(
                phrase(
                    "the variant type ",
                    mention_static(value.result_type),
                    f" has no alternative {value.label!r}",
                ),
                "qiec-row",
            )
        _require_entailed(
            RowContainment(
                smaller=TypeRow(fields=(RowField(label=value.label, type=payload),)),
                larger=target,
            ),
            context,
            f"injection into alternative {value.label!r}",
        )
        return value.result_type
    source = _variant_row(
        infer_value(value.variant, registry, context), "an embedded value"
    )
    target = _variant_row(value.result_type, "an embedding")
    _require_entailed(
        RowContainment(smaller=source, larger=target), context, "a variant embedding"
    )
    return value.result_type


def _infer_row_or_function_computation(
    computation: Apply | VariantCase | VariantSplit | LetRec,
    registry: KernelRegistry,
    context: CheckContext,
) -> ComputationType:
    """Infer an application, a variant case or split, or local recursion.

    Parameters
    ----------
    computation : Apply or VariantCase or VariantSplit or LetRec
        The computation.
    registry : KernelRegistry
        Declarations types are resolved against.
    context : CheckContext
        Bindings and row predicates in scope.

    Returns
    -------
    ComputationType
        The result type and the row performed.

    Raises
    ------
    KernelError
        If an application's function or argument has the wrong type or
        its recorded result or row disagrees, if a variant case names an
        alternative twice, names one the scrutinee lacks, misses one
        without a branch for the rest, or has branches of different
        types, if a split's parts are not entailed to combine into the
        scrutinee's row, or if a local definition is ill-typed.
    """
    if isinstance(computation, Apply):
        function = infer_value(computation.function, registry, context)
        if not isinstance(function, FunctionType):
            raise KernelError(
                phrase(
                    "application of a value of type ",
                    mention_static(function),
                    ", not a function type",
                ),
                "qiec-function",
            )
        argument = infer_value(computation.argument, registry, context)
        if not context.converts(argument, function.parameter):
            raise type_mismatch(
                phrase(
                    "function of type ",
                    mention_static(function),
                    " applied to a value of type ",
                    mention_static(argument),
                ),
                "qiec-function",
                expected=function.parameter,
                actual=argument,
            )
        if not context.converts(
            computation.result_type, function.result
        ) or not context.row_converts(computation.effects, function.effects):
            raise KernelError(
                "an application records another result or row than its function's type",
                "qiec-function",
            )
        return _checked_computation_type(
            function.effects, function.result, registry, context
        )
    if isinstance(computation, LetRec):
        names = [binding.binder.name for binding in computation.bindings]
        if len(set(names)) != len(names):
            raise KernelError("local definitions repeat a name", "qiec-function")
        group = context
        for binding in computation.bindings:
            if not context.converts(binding.binder.type, binding.function.result_type):
                raise type_mismatch(
                    phrase(
                        f"local definition {binding.binder.name!r} is bound at ",
                        mention_static(binding.binder.type),
                        " but has type ",
                        mention_static(binding.function.result_type),
                    ),
                    "qiec-function",
                    expected=binding.binder.type,
                    actual=binding.function.result_type,
                )
            group = group.extend(binding.binder)
        for binding in computation.bindings:
            _infer_lambda(binding.function, registry, group)
        return _infer_computation(computation.body, registry, group)
    if isinstance(computation, VariantSplit):
        row = _variant_row(
            infer_value(computation.scrutinee, registry, context), "a split scrutinee"
        )
        left = _variant_row(computation.left.binder.type, "a split part")
        right = _variant_row(computation.right.binder.type, "a split part")
        _require_entailed(
            RowCombination(left=left, right=right, result=row),
            context,
            "a variant split",
        )
        first = _infer_computation(
            computation.left.body, registry, context.extend(computation.left.binder)
        )
        second = _infer_computation(
            computation.right.body, registry, context.extend(computation.right.binder)
        )
        for side in (first, second):
            if not context.converts(side.result, computation.result_type):
                raise type_mismatch(
                    phrase(
                        "split branch returns ",
                        mention_static(side.result),
                        ", not ",
                        mention_static(computation.result_type),
                    ),
                    "qiec-row",
                    expected=computation.result_type,
                    actual=side.result,
                )
        return _checked_computation_type(
            first.effects.union(second.effects),
            computation.result_type,
            registry,
            context,
        )
    row = _variant_row(
        infer_value(computation.scrutinee, registry, context), "a case scrutinee"
    )
    labels = [branch.label for branch in computation.branches]
    if len(set(labels)) != len(labels):
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        raise KernelError(
            f"variant case repeats the alternative(s) {', '.join(repeated)}",
            "qiec-coverage",
        )
    if row.tail is not None:
        raise KernelError(
            phrase(
                "variant case on ",
                mention_static(VariantType(row=row)),
                " cannot name "
                f"the alternatives of {row.tail.name}; split the row instead",
            ),
            "qiec-coverage",
        )
    missing = [label for label in row.labels if label not in labels]
    if missing:
        raise KernelError(
            f"variant case is not exhaustive: missing {', '.join(missing)}",
            "qiec-coverage",
        )
    registry.validate_type(computation.result_type)
    effects = EMPTY_ROW
    for branch in computation.branches:
        payload = row.lookup(branch.label)
        if payload is None:
            raise KernelError(
                phrase(
                    f"variant case names {branch.label!r}, which ",
                    mention_static(VariantType(row=row)),
                    " does not have",
                ),
                "qiec-coverage",
            )
        if not context.converts(branch.binder.type, payload):
            raise type_mismatch(
                phrase(
                    f"alternative {branch.label!r} carries ",
                    mention_static(payload),
                    ", not ",
                    mention_static(branch.binder.type),
                ),
                "qiec-row",
                expected=branch.binder.type,
                actual=payload,
            )
        body = _infer_computation(branch.body, registry, context.extend(branch.binder))
        if not context.converts(body.result, computation.result_type):
            raise type_mismatch(
                phrase(
                    f"variant case branch {branch.label!r} returns ",
                    mention_static(body.result),
                    ", not ",
                    mention_static(computation.result_type),
                ),
                "qiec-row",
                expected=computation.result_type,
                actual=body.result,
            )
        effects = effects.union(body.effects)
    return _checked_computation_type(
        effects, computation.result_type, registry, context
    )


class ResumptionUse(dx.Model):
    """How many times a clause body may invoke its continuation.

    An interval rather than a count, because a `case` splits the paths
    through a body and different branches may resume different numbers of
    times. `minimum` is what every path does at least, `maximum` what
    some path does at most.

    Parameters
    ----------
    minimum : int
        The fewest invocations on any path.
    maximum : int or None
        The most on any path, or None for unbounded. None is the top of
        the lattice and is used wherever the analysis cannot bound the
        count, so an unbounded use is never mistaken for a small one.
    """

    minimum: int
    maximum: int | None

    def then(self, other: ResumptionUse) -> ResumptionUse:
        """Sequential composition: both run, so the counts add.

        Parameters
        ----------
        other : ResumptionUse
            What runs after this.

        Returns
        -------
        ResumptionUse
            The combined use. Unbounded on either side stays unbounded.
        """
        maximum = (
            None
            if self.maximum is None or other.maximum is None
            else self.maximum + other.maximum
        )
        return ResumptionUse(minimum=self.minimum + other.minimum, maximum=maximum)

    def join(self, other: ResumptionUse) -> ResumptionUse:
        """Alternation: one path or the other, so the interval widens.

        Parameters
        ----------
        other : ResumptionUse
            The alternative path's use.

        Returns
        -------
        ResumptionUse
            The interval covering both. The minimum drops to the smaller
            because some path now does that few, and the maximum rises to
            the larger for the same reason.
        """
        maximum = (
            None
            if self.maximum is None or other.maximum is None
            else max(self.maximum, other.maximum)
        )
        return ResumptionUse(minimum=min(self.minimum, other.minimum), maximum=maximum)


NEVER = ResumptionUse(minimum=0, maximum=0)
"""A computation that cannot invoke the continuation."""

ONCE = ResumptionUse(minimum=1, maximum=1)
"""A computation that invokes the continuation exactly once."""


def resumption_use(computation: Computation) -> ResumptionUse:
    """Count the continuation invocations along the paths of a body.

    A `resume` is lexical to the clause that encloses it, so a call
    contributes nothing: the callee has no access to this clause's
    continuation and cannot invoke it however it is written. That is what
    keeps the analysis exact rather than conservative across recursion.

    Parameters
    ----------
    computation : Computation
        The clause body to analyse.

    Returns
    -------
    ResumptionUse
        The interval of invocation counts over the body's paths.

    Raises
    ------
    KernelError
        If the term is of an unknown computation class.
    """
    if isinstance(computation, Resume):
        return ONCE
    if isinstance(
        computation,
        Return
        | Perform
        | Call
        | ApplyPure
        | CallAddress
        | InstanceAddress
        | HandlerReturnAddress,
    ):
        return NEVER
    if isinstance(computation, Bind):
        return resumption_use(computation.first).then(resumption_use(computation.then))
    if isinstance(computation, NewInstance | WithTraceAddresses | Mask):
        return resumption_use(computation.body)
    if isinstance(computation, Handle):
        # A `resume` inside a handled computation still names this
        # clause's continuation: handling an instance does not introduce
        # a new one, and the nested handler's own clauses are separate
        # declarations analysed on their own.
        return resumption_use(computation.computation)
    if isinstance(computation, If):
        return resumption_use(computation.then).join(
            resumption_use(computation.otherwise)
        )
    if isinstance(computation, Case):
        if not computation.bodies:
            return NEVER
        uses = [resumption_use(body) for body in computation.bodies]
        result = uses[0]
        for use in uses[1:]:
            result = result.join(use)
        return result
    if isinstance(computation, Apply):
        # A function's body cannot resume, so applying one resumes nothing.
        return NEVER
    if isinstance(computation, LetRec):
        return resumption_use(computation.body)
    if isinstance(computation, Traverse | Loop):
        # the body runs once per index, any number of times
        body = resumption_use(computation.body)
        return body.then(body)
    if isinstance(computation, VariantCase | VariantSplit | SumCase):
        bodies = (
            [branch.body for branch in computation.branches]
            if isinstance(computation, VariantCase | SumCase)
            else [computation.left.body, computation.right.body]
        )
        result = resumption_use(bodies[0])
        for body in bodies[1:]:
            result = result.join(resumption_use(body))
        return result
    raise InternalInvariantError(f"unknown computation term {computation!r}")


def check_resumption_grade(
    grade: ResumptionGrade | ResumptionInterval,
    use: ResumptionUse,
    *,
    subject: str,
) -> None:
    """Hold a clause body to the grade its declaration promises.

    Parameters
    ----------
    grade : ResumptionGrade or ResumptionInterval
        The declared grade.
    use : ResumptionUse
        What the body actually does, from `resumption_use`.
    subject : str
        What is being checked, named in any diagnostic.

    Raises
    ------
    KernelError
        If the body can resume more often than the grade allows, or, for
        a linear grade, if some path fails to resume at all. A grade is a
        promise other code relies on: a handler declared `0` may be
        compiled without keeping the continuation alive, so resuming
        anyway is not a stylistic matter.
    """
    maximum = use.maximum
    if isinstance(grade, ResumptionInterval):
        if use.minimum < grade.minimum or maximum is None or maximum > grade.maximum:
            raise KernelError(
                f"{subject} has lexical use [{use.minimum},{maximum}] outside "
                f"its resumption interval {grade.value}",
                "qiec-resumption",
            )
        return
    if grade is ResumptionGrade.ZERO:
        if maximum != 0:
            raise KernelError(
                f"{subject} declares grade 0 but can resume "
                f"{'any number of' if maximum is None else maximum} time(s)",
                "qiec-resumption",
            )
        return
    if grade is ResumptionGrade.AFFINE:
        if maximum is None or maximum > 1:
            raise KernelError(
                f"{subject} declares an affine grade but can resume "
                f"{'any number of' if maximum is None else maximum} times",
                "qiec-resumption",
            )
        return
    if grade is ResumptionGrade.LINEAR:
        if maximum is None or maximum > 1:
            raise KernelError(
                f"{subject} declares a linear grade but can resume "
                f"{'any number of' if maximum is None else maximum} times",
                "qiec-resumption",
            )
        if use.minimum < 1:
            raise KernelError(
                f"{subject} declares a linear grade but some path through "
                f"its body does not resume at all",
                "qiec-resumption",
            )
        return


__all__ = [
    "CheckContext",
    "ComputationSignature",
    "KernelError",
    "KernelRegistry",
    "ResumptionType",
    "StaticScope",
    "check_evidence",
    "check_request",
    "check_static",
    "check_type",
    "infer_computation",
    "infer_value",
    "validate_outcome_key",
]
