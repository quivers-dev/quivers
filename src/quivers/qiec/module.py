"""Serializable, whole-module containers for the QIEC kernel.

The small records in this module are the boundary returned by source-language
extension lowerers.  They contain declarations and checked computation graphs,
but never parser nodes, compiler objects, callbacks, or backend-specific data.
"""

from __future__ import annotations

from quivers._instances import InstanceTable
from quivers._values import HeldValue, OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec._string_graph_contract import validate_string_graph
from quivers.qiec._text_relation_contract import validate_text_relation
import didactic.api as dx

from collections.abc import Iterable, Mapping
from functools import cached_property, lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, get_args

from quivers.qiec._recheck_reads import (
    RecordingRegistry,
    rechecked_alike,
    reuse_witnessed,
)
from quivers.qiec.checking import (
    HOLE_OBSERVER,
    ComputationSignature,
    CheckContext,
    KernelError,
    KernelRegistry,
    infer_computation,
)
from quivers.qiec.holes import holes_in
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.axes import FiniteAxisError, registration_order
from quivers.qiec.erasure import ErasedForm, erased_layout
from quivers.qiec.families import FAMILIES, DistributionFamily
from quivers.qiec.foreign import (
    DeductionLinearGoal,
    DeductionBooleanChart,
    DeductionQuotient,
    DeductionWitness,
    StringGraphBeliefQuery,
    StringGraphQuery,
    JudgmentQuery,
    TapeSymbols,
    TextRelationQuery,
    DeductionBooleanOutcomes,
    DeductionOutcomeGrouping,
    DeductionOutcomeLaw,
    DeductionOutcomes,
    DeductionProofs,
)
from quivers.qiec.effects import (
    ComputationType,
    EffectDef,
    EffectRequest,
    EffectRow,
    HandlerDef,
    RowEntry,
    render_named_static,
    render_row,
)
from quivers.qiec.programs import ProgramEntry
from quivers._lazy import lazy_module
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.bijectors import find_bijector
from quivers.qiec.declared_bijectors import declared_bijector_table
from quivers.qiec.declared_families import (
    BIJECTOR_MEMBER_ROLES,
    FAMILY_MEMBER_ROLES,
    MOMENT_MEMBERS,
    POINT_MEMBERS,
    REQUIRED_FAMILY_MEMBERS,
    DeclaredBijector,
    DeclaredFamily,
    DeclaredMember,
    unfixed_binders,
)
from quivers.qiec.structures import StructureDecl, validate_structures
from quivers.qiec.identifiers import (
    ComputationId,
    EffectInstanceId,
    FamilyId,
    HandlerId,
    QIEC_ABI,
    SiteProvenance,
    SourceOrigin,
)
from quivers.qiec.kinds import (
    EffectBinder,
    IndexBinder,
    Telescope,
    TypeBinder,
    UserIndexSort,
    validate_telescope,
)
from quivers.qiec.rows import RowPredicate, RowTheory, row_of
from quivers.qiec.linearity import LinearityViolation, control_flow_violations
from quivers.qiec.tunneling import check_tunneling
from quivers.qiec.terms import (
    ApplyPure,
    Lambda,
    LetRec,
    Traverse,
    Loop,
    SumCase,
    VariantCase,
    VariantSplit,
    Bind,
    BijectorValue,
    Call,
    DistributionValue,
    CallAddress,
    Case,
    CaseMotive,
    Computation,
    Handle,
    HoleValue,
    If,
    InstanceAddress,
    Local,
    Mask,
    NewInstance,
    Perform,
    WithTraceAddresses,
)
from quivers.qiec.types import (
    NAT,
    REAL,
    EffectRef,
    EffectVariable,
    FunctionType,
    IndexVariable,
    RecordType,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
)
from quivers.qiec.names import member_name
from quivers.qiec.phrases import (
    joined,
    mention_name,
    mention_row,
    mention_static,
    phrase,
)

if TYPE_CHECKING:
    from quivers.qiec.rules import RulePresentation
    from quivers.qiec import (
        _deduction_guards,
        _deduction_witness,
        _structural_quotient,
        _text_relation_contract,
    )
else:
    # the relation contracts import the relation interfaces, which import
    # this module; they are read only when a module holds such a handler
    _text_relation_contract = lazy_module("quivers.qiec._text_relation_contract")
    # deduction guards and finite witnesses check rule presentations, whose
    # module imports this one; they are read only for deduction handlers
    _deduction_guards = lazy_module("quivers.qiec._deduction_guards")
    _deduction_witness = lazy_module("quivers.qiec._deduction_witness")
    _structural_quotient = lazy_module("quivers.qiec._structural_quotient")


type _BinderMaps = tuple[
    dict[str, TypeBinder], dict[str, IndexBinder], dict[str, EffectBinder]
]
"""The disjoint type, index, and effect namespaces of a telescope."""


class NamedEffectInstance(QiecModel):
    """A source name for one deterministically allocated lexical instance.

    Parameters
    ----------
    name
        The name requests resolve through; must be non-empty.
    entry
        The allocated instance and its interface application.
    origin
        Where the instance was declared.
    """

    name: str
    entry: RowEntry = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject an unnamed instance.

        Raises
        ------
        ValueError
            If the source name is empty. The name is how a request
            resolves to this instance, so an empty one names nothing.
        """
        if not self.name:
            raise ValueError("an effect instance name cannot be empty")


class NamedComputation(QiecModel):
    """One named QVR computation and its checked QIEC type.

    Parameters
    ----------
    id
        The computation's stable identity, which calls refer to.
    name
        The display name; must be non-empty and unique within the module.
    telescope
        The static parameters the computation abstracts over, in order.
    parameters
        The value parameters, in order; their names must be distinct and
        must not reuse a telescope binder's name.
    body
        The computation's body, with the parameters in scope.
    type
        The result type and effect row at the named calling boundary.
    origin
        Where the computation was declared.
    predicates
        The row predicates the computation assumes over its row binders:
        its body may rely on them, and each call must entail them.
    """

    id: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    telescope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    body: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    type: ComputationType = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    predicates: tuple[RowPredicate, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject a computation whose names collide or are absent.

        Raises
        ------
        ValueError
            If the name is empty, the telescope is malformed, two
            parameters share a name, or a parameter shadows a static
            binder. Shadowing is rejected so a name inside the body
            denotes one thing.
        """
        if not self.name:
            raise ValueError("a computation name cannot be empty")
        validate_telescope(self.telescope)
        static_names = {binder.name for binder in self.telescope}
        local_names = [parameter.name for parameter in self.parameters]
        if len(set(local_names)) != len(local_names):
            raise ValueError(f"duplicate parameter in computation {self.name!r}")
        overlap = static_names & set(local_names)
        if overlap:
            raise ValueError(
                f"computation {self.name!r} reuses static names as parameters: "
                f"{sorted(overlap)!r}"
            )


class _WeakenedComputation(NamedComputation):
    """A lowered body with a smaller closed row than its calling type.

    Parameters
    ----------
    body_effects
        The exact closed row inferred from the body. Each nominal instance
        and its applied effect also occur in the calling type's closed row.
    """

    body_effects: EffectRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _validate_weakening(self) -> None:
        """Require a strict nominal subrow of the closed calling type.

        Raises
        ------
        ValueError
            If either row is open or the body row is not a strict subrow.
        """
        if not _strict_closed_subrow(self.body_effects, self.type.effects):
            raise ValueError(
                "weakened body effects must be a strict nominal closed subrow"
            )


def _strict_closed_subrow(actual: EffectRow, declared: EffectRow) -> bool:
    """Check strict inclusion of two closed nominal rows.

    Parameters
    ----------
    actual
        The body row being checked against its declaration.
    declared
        The calling row naming all allowed instances and their interfaces.

    Returns
    -------
    bool
        Whether the body row drops at least one declared entry and every
        retained instance has the same applied effect.
    """
    return (
        actual.tail is None
        and declared.tail is None
        and set(actual.entries) < set(declared.entries)
    )


class QiecModule(QiecModel):
    """A complete, serializable QIEC compilation unit.

    ``source_protocol`` records the exact source route that produced the
    module.  The wire envelope separately records :data:`QIEC_ABI`, so neither
    endpoint can be guessed during deserialization or compiler integration.

    Parameters
    ----------
    module
        The module's name, from which every stable identity in it derives.
    source_protocol
        The source route that produced the module.
    distribution_families
        Custom distribution contracts, excluding executable implementations.
    declared_families
        The distribution families the module declares, each implemented
        by its member computations.
    declared_bijectors
        The bijectors the module declares, each implemented by its member
        computations.
    index_sorts
        The user-defined closed index sorts.
    families
        The indexed data families.
    constructors
        The family constructors.
    effects
        The effect interfaces.
    instances
        The module-scoped named effect instances.
    handlers
        The handler declarations.
    computations
        The named computations.
    entries
        The program entry points, each naming one of the computations.
    structures
        The structure declarations: objects, the headers and bodies of
        programs and deductions, relations, losses, encoders, decoders,
        and every other declaration the compiled runtime reads beside the
        computations, in source order.
    checking
        Whether the module is a checking program: it checks generic code
        at its module parameters' signatures and is never run.
    abstract
        The computations a checking program states and does not define:
        the members of its module parameters and sealed modules, each with
        its specified type and a body that is never run. A property that
        code needs of such a member, such as the totality a guard needs of
        what it calls, cannot be proved from a signature, so the code is
        checked relative to the member, and each instance's check
        discharges the property on the member it supplies. Only a
        checking program has abstract computations.
    gap
        The diagnostic of a program the module lowered without, because
        it uses a construct whose elaboration is not yet defined; empty
        when every program elaborated.
    erasure
        How the module was erased (`quivers.qiec.erasure`), or None for a
        module as it was elaborated. The registry checks the record and
        types the module's terms by it.
    abi
        The kernel ABI the module is expressed against; must equal
        :data:`QIEC_ABI`.
    """

    module: str
    source_protocol: str
    distribution_families: tuple[DistributionFamily, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    index_sorts: tuple[UserIndexSort, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    families: tuple[FamilyDecl, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    constructors: tuple[ConstructorDecl, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    effects: tuple[EffectDef, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    instances: tuple[NamedEffectInstance, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    handlers: tuple[HandlerDef, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    computations: tuple[NamedComputation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    entries: tuple[ProgramEntry, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    structures: tuple[StructureDecl, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    declared_families: tuple[DeclaredFamily, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    declared_bijectors: tuple[DeclaredBijector, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    checking: bool = False
    abstract: tuple[ComputationId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    gap: str = ""
    erasure: ErasedForm | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    abi: str = QIEC_ABI

    @cached_property
    def abstract_computations(self) -> Mapping[ComputationId, NamedComputation]:
        """The computations the module states and does not define, by identity.

        Returns
        -------
        Mapping[ComputationId, NamedComputation]
            Each abstract computation's declaration, at its specified
            type; empty unless the module is a checking program.
        """
        abstract = frozenset(self.abstract)
        return MappingProxyType(
            {item.id: item for item in self.computations if item.id in abstract}
        )

    def abstract_among(
        self,
        computations: Iterable[NamedComputation],
        copies: Mapping[ComputationId, ComputationId] = MappingProxyType({}),
    ) -> tuple[ComputationId, ...]:
        """The abstract computations among those a rewriting of the module keeps.

        A rewriting that drops a computation drops it from the abstract
        ones, and a copy of an abstract computation, such as its
        specialization at a call's static arguments, is abstract: its body
        is the placeholder its source states.

        Parameters
        ----------
        computations : Iterable[NamedComputation]
            The rewritten module's computations.
        copies : Mapping[ComputationId, ComputationId]
            What each computation that is a copy was copied from, which may
            itself be a copy; every other computation has its own identity.

        Returns
        -------
        tuple[ComputationId, ...]
            The identity of each computation that is abstract or a copy of
            an abstract one, in the computations' order.
        """
        abstract = frozenset(self.abstract)
        if not abstract:
            return ()
        found: list[ComputationId] = []
        for item in computations:
            source = item.id
            while source in copies:
                source = copies[source]
            if source in abstract:
                found.append(item.id)
        return tuple(found)

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject a module whose identity or ABI is missing or wrong.

        Raises
        ------
        ValueError
            If the module name or source protocol is empty, or the ABI is
            not the one this kernel speaks. The ABI is checked here as
            well as at the wire envelope so a module built in process
            cannot claim a version it was not built for. Also if a
            structure declaration's identity is not derived from the
            module or repeats, a structure term refers to a declaration
            the module does not have, or a module that is not a checking
            program has an abstract computation.
        """
        if not isinstance(self.module, str) or not self.module:
            raise ValueError("a QIEC module name cannot be empty")
        if not isinstance(self.source_protocol, str) or not self.source_protocol:
            raise ValueError("a QIEC source protocol cannot be empty")
        if self.abi != QIEC_ABI:
            raise ValueError(f"QIEC module ABI must be {QIEC_ABI!r}")
        _require_unique(
            (sort.name for sort in self.index_sorts),
            subject="index sort name",
        )
        _require_unique((family.id for family in self.families), subject="family ID")
        _require_unique(
            (family.name for family in self.families), subject="family name"
        )
        _require_unique(
            (constructor.id for constructor in self.constructors),
            subject="constructor ID",
        )
        _require_unique((effect.ref.id for effect in self.effects), subject="effect ID")
        _require_unique(
            (effect.ref.name for effect in self.effects), subject="effect name"
        )
        _require_unique(
            (instance.entry.instance for instance in self.instances),
            subject="effect-instance ID",
        )
        _require_unique(
            (instance.name for instance in self.instances),
            subject="effect-instance name",
        )
        _require_unique((handler.id for handler in self.handlers), subject="handler ID")
        _require_unique(
            (handler.name for handler in self.handlers), subject="handler name"
        )
        _require_unique(
            (computation.name for computation in self.computations),
            subject="computation name",
        )
        if self.abstract and not self.checking:
            raise ValueError(
                "a QIEC module that is run defines every computation; only a "
                "checking program has abstract computations"
            )
        _require_unique(self.abstract, subject="abstract computation")
        if not set(self.abstract) <= {item.id for item in self.computations}:
            raise ValueError("an abstract computation is not one of the module's")

        declared_constructors = {
            constructor.id: constructor for constructor in self.constructors
        }
        family_ids = {family.id for family in self.families}
        expected_constructor_ids = {
            constructor
            for family in self.families
            for constructor in family.constructors
        }
        if set(declared_constructors) != expected_constructor_ids:
            raise ValueError(
                "module constructors must exactly match the constructors named by families"
            )
        if any(
            constructor.family not in family_ids
            for constructor in declared_constructors.values()
        ):
            raise ValueError("a module constructor names an unknown family")

        effect_ids = {effect.ref.id for effect in self.effects}
        if any(
            instance.entry.effect.id not in effect_ids for instance in self.instances
        ):
            raise ValueError("an effect instance names an unknown interface")
        if any(handler.effect.id not in effect_ids for handler in self.handlers):
            raise ValueError("a handler names an unknown effect interface")
        for item in (*self.instances, *self.computations):
            if item.origin.module != self.module:
                raise ValueError("source origin belongs to another QIEC module")
            if item.origin.source_protocol != self.source_protocol:
                raise ValueError("source origin uses another source protocol")
        validate_structures(self.module, self.structures)


def _children(node: object) -> tuple[object, ...]:
    """The parts of a node a structural walk descends into.

    Parameters
    ----------
    node : object
        A kernel node, a tuple of nodes, or a leaf.

    Returns
    -------
    tuple[object, ...]
        A tuple's items, a record's field values, or nothing for a leaf.
    """
    if isinstance(node, tuple):
        return node
    if isinstance(node, QiecModel):
        return tuple(getattr(node, name) for name in type(node).__field_specs__)
    return ()


_COMPUTATION_TERMS: tuple[type[QiecModel], ...] = get_args(Computation.__value__)
"""Computation classes a value search does not enter."""

_STATIC_TERMS: tuple[type[QiecModel], ...] = (
    *get_args(TypeExpr.__value__),
    TypeRow,
    EffectRow,
)
"""Type classes a value search does not enter."""

_UNSEARCHED: tuple[type[QiecModel], ...] = (*_COMPUTATION_TERMS, *_STATIC_TERMS)
"""Every class a value search stops at."""


@lru_cache(maxsize=512)
def _return_observes_address(handler: HandlerDef) -> bool:
    """Whether the authored return can execute another computation with a trace.

    Parameters
    ----------
    handler : HandlerDef
        The checked declaration.

    Returns
    -------
    bool
        Whether to allocate a distinct address for its return activations.
    """
    clause = handler.return_clause
    if handler.implementation != "authored" or clause is None:
        return False
    pending: list[object] = [clause.body]
    while pending:
        item = pending.pop()
        if isinstance(item, Perform | Call | Handle):
            return True
        pending.extend(_children(item))
    return False


def _value_functions(term: object) -> tuple[Computation, ...]:
    """The bodies of the function values written in a term's values.

    Parameters
    ----------
    term : object
        A computation or value, whose value positions are searched.

    Returns
    -------
    tuple[Computation, ...]
        The body of every function value found, outermost first; the
        bodies themselves are not searched.
    """
    found: list[Computation] = []
    pending: list[object] = list(_children(term))
    while pending:
        item = pending.pop()
        if isinstance(item, Lambda):
            found.append(item.body)
        elif isinstance(item, tuple):
            pending.extend(item)
        elif isinstance(item, QiecModel) and not isinstance(item, _UNSEARCHED):
            pending.extend(_children(item))
    return tuple(found)


def _structural_children(term: Computation) -> tuple[Computation, ...]:
    """The computations a computation contains, function bodies included.

    Parameters
    ----------
    term : Computation
        The computation.

    Returns
    -------
    tuple[Computation, ...]
        Its immediate subcomputations, followed by the bodies of the
        function values it builds.
    """
    if isinstance(term, Bind):
        nested: tuple[Computation, ...] = (term.first, term.then)
    elif isinstance(term, Handle):
        nested = (term.computation,)
    elif isinstance(term, Case):
        nested = term.bodies
    elif isinstance(term, If):
        nested = (term.then, term.otherwise)
    elif isinstance(term, NewInstance | WithTraceAddresses | Mask | Traverse | Loop):
        nested = (term.body,)
    elif isinstance(term, VariantCase | SumCase):
        nested = tuple(branch.body for branch in term.branches)
    elif isinstance(term, VariantSplit):
        nested = (term.left.body, term.right.body)
    elif isinstance(term, LetRec):
        nested = (
            *(binding.function.body for binding in term.bindings),
            term.body,
        )
    else:
        nested = ()
    return (*nested, *_value_functions(term))


_NAMED_LAWS = "_quivers_named_laws"
"""Where a body keeps the family and bijector names `named_laws` found in it."""


def named_laws(body: Computation) -> frozenset[str]:
    """The distribution families and bijectors a body constructs.

    A body is immutable, so it is walked once and keeps what was found.

    Parameters
    ----------
    body : Computation
        The body to walk.

    Returns
    -------
    frozenset[str]
        The name of every family and bijector constructed, at any depth.
    """
    kept = body.__dict__.get(_NAMED_LAWS)
    if kept is not None:
        return kept
    names: set[str] = set()
    pending: list[object] = [body]
    while pending:
        item = pending.pop()
        if isinstance(item, _STATIC_TERMS):
            continue
        if isinstance(item, DistributionValue):
            names.add(item.name)
        elif isinstance(item, BijectorValue):
            names.add(item.bijector)
        pending.extend(_children(item))
    found = frozenset(names)
    body.__dict__[_NAMED_LAWS] = found
    return found


_REFERENCES = "_quivers_references"
"""Where a body keeps the calls and handlers `_references` found in it."""


def _references(
    body: Computation,
) -> tuple[frozenset[ComputationId], frozenset[HandlerId]]:
    """The computations a body calls and the handlers it installs, directly.

    A body is immutable, so it is walked once and keeps what was found.

    Parameters
    ----------
    body : Computation
        The body to walk.

    Returns
    -------
    tuple[frozenset[ComputationId], frozenset[HandlerId]]
        The callee of every call and pure application, and the handler of
        every ``Handle``, at any depth.
    """
    kept = body.__dict__.get(_REFERENCES)
    if kept is not None:
        return kept
    calls: set[ComputationId] = set()
    handlers: set[HandlerId] = set()
    pending: list[Computation] = [body]
    while pending:
        term = pending.pop()
        if isinstance(term, Call | ApplyPure):
            calls.add(term.callee)
        elif isinstance(term, Handle):
            handlers.add(term.handler)
        pending.extend(_structural_children(term))
    found = (frozenset(calls), frozenset(handlers))
    body.__dict__[_REFERENCES] = found
    return found


def called_computations(body: Computation) -> frozenset[ComputationId]:
    """The computations a body calls, directly.

    Parameters
    ----------
    body : Computation
        The body to walk.

    Returns
    -------
    frozenset[ComputationId]
        The callee of every call and pure application in the body, at any depth.
    """
    return _references(body)[0]


def installed_handlers(body: Computation) -> frozenset[HandlerId]:
    """The handlers a body installs, directly.

    Parameters
    ----------
    body : Computation
        The body to walk.

    Returns
    -------
    frozenset[HandlerId]
        The handler of every ``Handle`` in the body, at any depth.
    """
    return _references(body)[1]


def _first_handled_call(
    root: ComputationId,
    by_id: dict[ComputationId, NamedComputation],
    visited: set[ComputationId],
) -> NamedComputation | None:
    """Find a reachable installed handler hidden by an empty result row.

    Parameters
    ----------
    root
        The closed computation starting the search.
    by_id
        The checked computations in the module.
    visited
        Shared cache of traversed computations, filled in place. A
        caller refuses on the first hit before reusing this cache.

    Returns
    -------
    NamedComputation or None
        The first computation that installs a handler, if any.
    """
    pending = [root]
    while pending:
        identity = pending.pop()
        if identity in visited:
            continue
        visited.add(identity)
        computation = by_id[identity]
        if installed_handlers(computation.body):
            return computation
        pending.extend(called_computations(computation.body))
    return None


def reached_handlers(module: QiecModule, root: ComputationId) -> frozenset[HandlerId]:
    """The handlers a run of one computation may install.

    Every computation the root reaches through calls is walked, and so is
    every clause of an authored handler one of them installs, since a
    clause body may call and install further. A law of a declared family,
    or a declared bijector, runs its members, which are walked where it is
    constructed.

    Parameters
    ----------
    module : QiecModule
        The module.
    root : ComputationId
        The computation run.

    Returns
    -------
    frozenset[HandlerId]
        The identity of every handler installed along the way.
    """
    remembered = _REACHED_HANDLERS.get(module)
    if remembered is None:
        remembered = _REACHED_HANDLERS.setdefault(module, {})
    found = remembered.get(root)
    if found is None:
        _, handlers = _execution_reachability(module, root)
        found = frozenset(handlers)
        remembered[root] = found
    return found


_REACHED_HANDLERS: InstanceTable[
    QiecModule, dict[ComputationId, frozenset[HandlerId]]
] = InstanceTable()
"""The handlers each computation of each module seen may install.

A module is an immutable value, so the walk of one root never changes; a
changed module is a different key and is walked afresh.
"""


def _execution_reachability(
    module: QiecModule, root: ComputationId
) -> tuple[set[ComputationId], set[HandlerId]]:
    """Walk the computations and handler clauses reachable from one root.

    Parameters
    ----------
    module, root
        The checked module and the selected computation.

    Returns
    -------
    tuple
        The reached computations and installed handlers, respectively.
        Reachability is conservative across branches, handler clauses, and
        the members of a declared law constructed.
    """
    members = {
        declaration.name: tuple(member.computation for member in declaration.members)
        for declaration in (*module.declared_families, *module.declared_bijectors)
    }
    computations = {computation.id: computation for computation in module.computations}
    handlers = {handler.id: handler for handler in module.handlers}
    seen_computations: set[ComputationId] = set()
    found: set[HandlerId] = set()
    bodies: list[Computation] = []
    pending = [root]
    while pending or bodies:
        while pending:
            identity = pending.pop()
            if identity in seen_computations or identity not in computations:
                continue
            seen_computations.add(identity)
            bodies.append(computations[identity].body)
        if not bodies:
            break
        body = bodies.pop()
        pending.extend(called_computations(body))
        if members:
            for name in named_laws(body):
                pending.extend(members.get(name, ()))
        for handler in installed_handlers(body):
            if handler in found:
                continue
            found.add(handler)
            declaration = handlers.get(handler)
            if declaration is None:
                continue
            bodies.extend(
                clause.body for clause in declaration.clauses if clause.body is not None
            )
            if declaration.return_clause is not None:
                bodies.append(declaration.return_clause.body)
    return seen_computations, found


def program_computations(module: QiecModule) -> frozenset[ComputationId]:
    """The computations that hold programs and their own helpers.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    frozenset[ComputationId]
        The identity of every entry point's computation and of every
        computation the elaboration made for a program, such as a
        marginalization helper or a scan's recurrence: what a target
        renders from the program's plan rather than as a computation
        of its own.
    """
    entries = {entry.computation for entry in module.entries}
    return frozenset(
        computation.id
        for computation in module.computations
        if computation.id in entries
        or computation.origin.structural_path[:1] == ("programs",)
    )


def reachable_computations(module: QiecModule) -> frozenset[ComputationId]:
    """The computations a program reaches.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    frozenset[ComputationId]
        The identity of every entry point's computation and of every
        computation it calls, transitively.
    """
    by_id = {computation.id: computation for computation in module.computations}
    found: set[ComputationId] = set()
    pending = [entry.computation for entry in module.entries]
    while pending:
        identity = pending.pop()
        if identity in found or identity not in by_id:
            continue
        found.add(identity)
        pending.extend(called_computations(by_id[identity].body))
    return frozenset(found)


def _require_unique(values: object, *, subject: str) -> None:
    """Reject a repeated identity in a module-level collection.

    Parameters
    ----------
    values : object
        An iterable of hashable identities.
    subject : str
        What is being checked, named in the diagnostic.

    Raises
    ------
    ValueError
        If any value repeats. Two declarations sharing an identity would
        make a reference to it ambiguous.
    """
    materialized = tuple(values)  # type: ignore[arg-type]
    if len(set(materialized)) != len(materialized):
        raise ValueError(f"duplicate {subject} in QIEC module")


_RECHECKED = "_quivers_rechecked"
"""The instance entry that marks a module whose bodies passed the recheck;
it holds the typed holes the recheck met."""

type HoleObservation = tuple[str, HoleValue, CheckContext]
"""A typed hole the recheck met: its computation, the hole, and its context."""


def declaration_registry(module: QiecModule) -> KernelRegistry:
    """Resolve a module's declarations and signatures without its bodies.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    KernelRegistry
        Its families, constructors, effects, instance names, computation
        signatures, and handlers, against which a body can be checked, and
        whether it is axis-erased, which decides the type system its
        bodies are checked in.

    Raises
    ------
    KernelError
        If a declaration is ill-formed or an instance's interface is
        unknown.
    """
    try:
        layout = erased_layout(module)
    except ValueError as error:
        raise KernelError(str(error), "qiec-erasure") from error
    registry = KernelRegistry(
        distribution_families=(
            *module.distribution_families,
            *(item.contract for item in module.declared_families),
        ),
        bijectors=declared_bijector_table(module),
        computation_bodies={item.id: item.body for item in module.computations},
        layout=layout,
    )
    for family in module.families:
        registry.register_family(family)
    # A field indexing a tensor by a finite family is checked against that
    # family's constructors, so they are registered first.
    try:
        constructors = registration_order(module.families, module.constructors)
    except FiniteAxisError as error:
        raise KernelError(
            error.message if error.phrase is None else error.phrase,
            error.code,
        ) from error
    for constructor in constructors:
        registry.register_constructor(constructor)
    for effect in module.effects:
        registry.register_effect(effect)
    for instance in module.instances:
        _validate_closed_effect_instance(instance)
        registry.validate_static(instance.entry.effect)
        declared = registry.effects.get(instance.entry.effect.id)
        if declared is None or not declared.matches(instance.entry.effect):
            raise KernelError(
                f"unknown effect interface for instance {instance.name!r}",
                "qiec-unbound",
            )
        registry.instance_names[instance.entry.instance] = instance.name
    # Every computation signature is registered before any body is
    # rechecked, for the same reason the lowerer collects them first: a
    # body may call a computation declared after it, and two may call
    # each other.
    for computation in module.computations:
        registry.register_computation(
            ComputationSignature(
                id=computation.id,
                name=computation.name,
                telescope=computation.telescope,
                parameters=tuple(
                    parameter.type for parameter in computation.parameters
                ),
                result=computation.type.result,
                effects=computation.type.effects,
                predicates=computation.predicates,
            )
        )
    for handler in module.handlers:
        registry.register_handler(handler)
    return registry


def _member_computation(
    owner: str,
    member: DeclaredMember,
    by_id: Mapping[ComputationId, NamedComputation],
) -> NamedComputation:
    """The computation a declared member names.

    Parameters
    ----------
    owner : str
        The declaration's name, for diagnostics.
    member : DeclaredMember
        The member.
    by_id : Mapping[ComputationId, NamedComputation]
        The module's computations by identity.

    Returns
    -------
    NamedComputation
        The member's computation.

    Raises
    ------
    KernelError
        If the module has no such computation.
    """
    computation = by_id.get(member.computation)
    if computation is None:
        raise KernelError(
            f"member {member.role!r} of {owner!r} names no computation of the module",
            "qiec-declared-law",
        )
    return computation


def _moment_type(value_type: TypeExpr) -> TypeExpr:
    """The type of a moment of a law over a value type.

    A moment is real wherever the value has an entry: an integer-valued
    law has a real mean.

    Parameters
    ----------
    value_type : TypeExpr
        The law's value type.

    Returns
    -------
    TypeExpr
        ``Real`` for a scalar value, otherwise a real tensor of the value's
        shape.
    """
    shape = tensor_shape(value_type)
    return REAL if shape is None else tensor_type(REAL, shape[1])


def _check_member_signature(
    owner: str,
    role: str,
    computation: NamedComputation,
    telescope: Telescope,
    parameters: tuple[TypeExpr, ...],
    result: TypeExpr,
    random_only: bool,
) -> None:
    """Check that a member computation has the signature its role gives it.

    Parameters
    ----------
    owner : str
        The declaration's name, for diagnostics.
    role : str
        The member's role.
    computation : NamedComputation
        The member's computation.
    telescope : Telescope
        The declaration's telescope, which the member shares.
    parameters : tuple[TypeExpr, ...]
        The parameter types the role gives the member.
    result : TypeExpr
        The result type the role gives it.
    random_only : bool
        Whether the member may perform on ``random`` instances; otherwise
        it must be pure.

    Raises
    ------
    KernelError
        If the telescope, a parameter, the result, or the row differs.
    """
    actual = tuple(local.type for local in computation.parameters)
    if computation.telescope != telescope or actual != parameters:
        raise KernelError(
            phrase(
                f"member {role!r} of {owner!r} must take the declaration's binders "
                "and (",
                *joined([mention_static(item) for item in parameters], ", "),
                ")",
            ),
            "qiec-declared-law",
        )
    if computation.type.result != result:
        raise KernelError(
            phrase(
                f"member {role!r} of {owner!r} must return ",
                mention_static(result),
                ", not ",
                mention_static(computation.type.result),
            ),
            "qiec-declared-law",
        )
    entries = computation.type.effects.entries
    if (computation.type.effects.tail is not None) or any(
        not random_only or entry.effect.name != "Random" for entry in entries
    ):
        allowed = "only on a Random instance" if random_only else "no effects"
        raise KernelError(
            f"member {role!r} of {owner!r} may perform {allowed}",
            "qiec-declared-law",
        )


def validate_declared_laws(module: QiecModule) -> None:
    """Check the members of every declared family and bijector.

    A family gives ``log_density`` and ``sample`` and may give the rest of
    [`FAMILY_MEMBER_ROLES`][quivers.qiec.declared_families.FAMILY_MEMBER_ROLES];
    a bijector gives all of
    [`BIJECTOR_MEMBER_ROLES`][quivers.qiec.declared_families.BIJECTOR_MEMBER_ROLES].
    Each member takes the declaration's binders and parameters, then its
    own value, and only ``sample`` may perform, and only on ``random``.

    Parameters
    ----------
    module : QiecModule
        The module.

    Raises
    ------
    KernelError
        If a role is unknown, repeated, or missing, a member's signature
        differs from its role's, a bijector's binder is fixed by no shape, two
        declarations share a name, or a bijector has a registered
        bijector's name.
    """
    by_id = {item.id: item for item in module.computations}
    bijector_names = [item.name for item in module.declared_bijectors]
    if len(set(bijector_names)) != len(bijector_names):
        raise KernelError(
            "declared bijectors must have distinct names", "qiec-declared-law"
        )
    shadowed = sorted(name for name in bijector_names if find_bijector(name))
    if shadowed:
        raise KernelError(
            f"declared bijector {', '.join(map(repr, shadowed))} has the name of a "
            "registered bijector",
            "qiec-declared-law",
        )
    for family in module.declared_families:
        if len(family.contract.parameters) != len(family.parameter_types):
            raise KernelError(
                f"distribution {family.name!r} has the wrong number of parameter types",
                "qiec-declared-law",
            )
        for parameter, declared in zip(
            family.contract.parameters, family.parameter_types, strict=True
        ):
            if (
                parameter.structured_type is not None
                or isinstance(declared, RecordType)
            ) and parameter.structured_type != declared:
                raise KernelError(
                    f"parameter {parameter.name!r} of {family.name!r} disagrees with its declared type",
                    "qiec-declared-law",
                )
        roles = [member.role for member in family.members]
        unknown = sorted(set(roles) - set(FAMILY_MEMBER_ROLES))
        missing = sorted(REQUIRED_FAMILY_MEMBERS - set(roles))
        if unknown or missing or len(set(roles)) != len(roles):
            raise KernelError(
                f"distribution {family.name!r} must give log_density, and each "
                f"member at most once, among {', '.join(FAMILY_MEMBER_ROLES)}; "
                f"unknown {unknown}, missing {missing}",
                "qiec-declared-law",
            )
        if family.contract.support == "extended_positive" and (
            family.value_type != REAL
            or "log_ccdf" not in roles
            or MOMENT_MEMBERS.intersection(roles)
        ):
            raise KernelError(
                f"extended_positive distribution {family.name!r} requires scalar Real, "
                "log_ccdf and no finite moment declarations",
                "qiec-declared-law",
            )
        for member in family.members:
            computation = _member_computation(family.name, member, by_id)
            own: tuple[TypeExpr, ...] = (
                (family.value_type,)
                if member.role in POINT_MEMBERS
                else (REAL,)
                if member.role == "quantile"
                else ()
            )
            result = (
                REAL
                if member.role in POINT_MEMBERS
                else _moment_type(family.value_type)
                if member.role in MOMENT_MEMBERS
                else family.value_type
            )
            _check_member_signature(
                family.name,
                member.role,
                computation,
                family.telescope,
                (*family.parameter_types, *own),
                result,
                member.role == "sample",
            )
    for bijector in module.declared_bijectors:
        roles = [member.role for member in bijector.members]
        if sorted(roles) != sorted(BIJECTOR_MEMBER_ROLES):
            raise KernelError(
                f"bijector {bijector.name!r} must give "
                f"{', '.join(BIJECTOR_MEMBER_ROLES)} once each, not "
                f"{', '.join(roles)}",
                "qiec-declared-law",
            )
        unfixed = unfixed_binders(
            bijector.telescope,
            (*bijector.parameter_types, bijector.domain_type),
        )
        if unfixed:
            raise KernelError(
                f"bijector {bijector.name!r} binds {', '.join(unfixed)}, which "
                "no parameter's or domain value's shape fixes",
                "qiec-declared-law",
            )
        signatures: dict[str, tuple[TypeExpr, TypeExpr]] = {
            "forward": (bijector.domain_type, bijector.codomain_type),
            "inverse": (bijector.codomain_type, bijector.domain_type),
            "log_abs_det_jacobian": (bijector.domain_type, REAL),
        }
        for member in bijector.members:
            computation = _member_computation(bijector.name, member, by_id)
            argument, result = signatures[member.role]
            _check_member_signature(
                bijector.name,
                member.role,
                computation,
                bijector.telescope,
                (*bijector.parameter_types, argument),
                result,
                False,
            )


def validate_module(module: QiecModule) -> KernelRegistry:
    """Recheck a whole lowered module and return its resolved registry.

    This is deliberately independent of the lowerer. It rebuilds the
    registry from the module's own declarations and rechecks every body
    against it, so a module that arrived from elsewhere, or from a
    lowerer with a bug, is held to the same standard as one just built.

    A module is immutable and the recheck reads nothing else, so the bodies
    of one instance are rechecked once. Every call resolves a registry of
    its own, which the caller may extend.

    Parameters
    ----------
    module : QiecModule
        The lowered module to recheck.

    Returns
    -------
    KernelRegistry
        The registry resolved from the module's declarations, for a
        caller that wants to check further terms against it.

    Raises
    ------
    KernelError
        If the ABI does not match, a declaration is ill-formed, an
        instance or index sort is undeclared, a body fails to check, or
        an inferred type does not conform to the declared one.
    """

    if module.abi != QIEC_ABI:
        raise KernelError(f"unsupported QIEC ABI {module.abi!r}", "qiec-route")
    rechecked = _RECHECKED in module.__dict__
    if not rechecked:
        _validate_index_sorts(module)
    names = [
        *(item.name for item in module.distribution_families),
        *(item.name for item in module.declared_families),
    ]
    if len(set(names)) != len(names) or any(name in FAMILIES for name in names):
        raise KernelError(
            "custom distribution contracts must have distinct nonbuiltin names",
            "qiec-declared-law",
        )
    validate_declared_laws(module)
    registry = declaration_registry(module)
    if not rechecked:
        guard_bodies: dict[ComputationId, NamedComputation] | None = None
        for handler in module.handlers:
            if isinstance(handler.foreign, DeductionLinearGoal):
                from quivers.qiec.linear_deduction import validate_linear_goal

                validate_linear_goal(handler, handler.foreign, registry, module.module)
            elif isinstance(handler.foreign, TextRelationQuery):
                validate_text_relation(handler, handler.foreign, registry)
            elif isinstance(handler.foreign, JudgmentQuery):
                from quivers.qiec._judgment_query import validate_judgment

                validate_judgment(handler, handler.foreign, registry, module.module)
            elif isinstance(handler.foreign, TapeSymbols):
                _text_relation_contract.validate_tape_symbols(
                    handler, handler.foreign, registry
                )
            elif isinstance(handler.foreign, StringGraphQuery | StringGraphBeliefQuery):
                validate_string_graph(handler, handler.foreign, registry)
            elif isinstance(handler.foreign, DeductionBooleanChart):
                from quivers.qiec._boolean_chart import validate_boolean_chart

                validate_boolean_chart(handler, handler.foreign, registry)
            elif isinstance(handler.foreign, DeductionQuotient):
                _structural_quotient.validate_quotient(
                    handler, handler.foreign, registry
                )
            elif isinstance(handler.foreign, DeductionWitness):
                presentation = _deduction_witness.validate_witness(
                    handler, handler.foreign, registry, module.module
                )
                if presentation.conditions:
                    guard_bodies = _check_deduction_guard_scope(
                        module, registry, presentation, guard_bodies
                    )
            elif isinstance(
                handler.foreign,
                DeductionOutcomes | DeductionProofs | DeductionBooleanOutcomes,
            ):
                from quivers.qiec.deduction_outcomes import validate_outcome_adapter

                validate_outcome_adapter(handler, handler.foreign, registry)
                if isinstance(handler.foreign, DeductionOutcomes | DeductionProofs):
                    from quivers.qiec.rules import RulePresentation

                    chart = (
                        handler.foreign.chart
                        if isinstance(handler.foreign, DeductionProofs)
                        else handler.foreign
                    )
                    presentation = chart.presentation
                    assert isinstance(presentation, RulePresentation)
                    if presentation.conditions:
                        guard_bodies = _check_deduction_guard_scope(
                            module, registry, presentation, guard_bodies
                        )
            elif isinstance(handler.foreign, DeductionOutcomeGrouping):
                from quivers.qiec.deduction_outcomes import validate_outcome_grouping

                validate_outcome_grouping(handler, handler.foreign, registry)
            elif isinstance(handler.foreign, DeductionOutcomeLaw):
                from quivers.qiec.deduction_outcomes import validate_outcome_law

                validate_outcome_law(handler, handler.foreign, registry)
        observations = _recheck_bodies(module, registry)
        require_control_flow_linearity(module)
        from quivers.qiec._resumption_intervals import _check_interval_installations

        _check_interval_installations(module)
        module.__dict__[_RECHECKED] = observations
    return registry


def _check_deduction_guard_scope(
    module: QiecModule,
    registry: KernelRegistry,
    presentation: RulePresentation,
    guard_bodies: dict[ComputationId, NamedComputation] | None,
) -> dict[ComputationId, NamedComputation]:
    """Check a presentation's guarded rules against the containing module.

    Parameters
    ----------
    module : QiecModule
        The outer module owning the checked guard bodies.
    registry : KernelRegistry
        The outer module's checked families and constructors.
    presentation : RulePresentation
        The nested rule presentation with its guard descriptors.
    guard_bodies : dict[ComputationId, NamedComputation] or None
        A reusable index of the guard bodies, built when absent.

    Returns
    -------
    dict[ComputationId, NamedComputation]
        The computation index for any later checked handlers.

    Raises
    ------
    KernelError
        If a guard or its captured declarations disagree with the containing
        module, the guards call abstractly a computation that is not one
        of the module's abstract computations, the recursive computations
        the presentation carries are not exactly those the guards' calls
        reach in the module, or the size-change check does not prove them
        total.
    """
    if guard_bodies is None:
        guard_bodies = {body.id: body for body in module.computations}
    abstract = module.abstract_computations
    for callee in presentation.abstract:
        outer = abstract.get(callee.id)
        if (
            outer is None
            or _deduction_guards._guard_in_scope(outer, presentation.name) != callee
        ):
            raise KernelError(
                f"deduction rule guards call {callee.name!r} abstractly, which "
                "is not an abstract computation of the containing module; only "
                "a checking program states abstract computations",
                "qiec-deduction-rule-guard",
            )
    carried: dict[ComputationId, NamedComputation] = {}
    for guard in presentation.conditions:
        outer = guard_bodies.get(guard.id)
        scoped = None
        if outer is not None:
            if isinstance(guard, _deduction_guards._TermGuard):
                owner = FamilyId.owned(
                    module.module,
                    member_name(presentation.name, "Item"),
                    "family",
                    member_name(presentation.name, "Item"),
                )
                families, constructors = guard.declarations
                if (
                    guard.item_family.id != owner
                    or any(registry.families.get(item.id) != item for item in families)
                    or any(
                        registry.constructors.get(item.id) != item
                        for item in constructors
                    )
                ):
                    raise KernelError(
                        f"deduction term guard {guard.name!r} must capture "
                        "its exact outer declarations",
                        "qiec-deduction-rule-guard",
                    )
                try:
                    scoped = _deduction_guards._term_guard_in_scope(
                        outer,
                        presentation.name,
                        _deduction_guards.GuardScope(
                            item_family=guard.item_family,
                            item_constructors=guard.item_constructors,
                            term_labels=guard.term_labels,
                            data_label_types=guard.data_label_types,
                            families=tuple(registry.families.values()),
                            constructors=tuple(registry.constructors.values()),
                        ),
                        module.abstract_computations,
                        guard_bodies,
                    )
                except _deduction_guards.RuleError as error:
                    raise KernelError(
                        str(error), error.code or "qiec-deduction-rule-guard"
                    ) from error
                except dx.ValidationError as error:
                    raise KernelError(
                        str(error), "qiec-deduction-rule-guard"
                    ) from error
            else:
                scoped = _deduction_guards._guard_in_scope(outer, presentation.name)
        if scoped != guard:
            raise KernelError(
                f"deduction rule guard {guard.name!r} must match "
                "the outer module's checked computation",
                "qiec-deduction-rule-guard",
            )
        try:
            reached = _deduction_guards.total_callees(
                guard, guard_bodies, abstract, presentation.name
            )
            if not isinstance(guard, _deduction_guards._TermGuard):
                _deduction_guards.check_total_callees(
                    guard,
                    {item.id: item for item in reached},
                    _deduction_guards.GuardCarriers.of(
                        registry.families.values(), registry.constructors.values()
                    ),
                    abstract,
                )
        except _deduction_guards.RuleError as error:
            raise KernelError(
                str(error), error.code or "qiec-deduction-rule-guard"
            ) from error
        carried.update((item.id, item) for item in reached)
    if tuple(carried[identity] for identity in sorted(carried, key=str)) != (
        presentation.total
    ):
        raise KernelError(
            "deduction rule guards must carry exactly the outer module's "
            "checked computations their recursive calls reach",
            "qiec-deduction-rule-guard",
        )
    return guard_bodies


def module_linearity(module: QiecModule) -> tuple[LinearityViolation, ...]:
    """Every multi-shot installation whose shots can each resume one token.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    tuple[LinearityViolation, ...]
        The violations `control_flow_violations` finds.
    """
    return control_flow_violations(
        {item.id: (item.name, item.body) for item in module.computations},
        {item.id: item for item in module.handlers},
        {
            operation.id: operation.name
            for effect in module.effects
            for operation in effect.operations
        },
    )


def require_control_flow_linearity(module: QiecModule) -> None:
    """Refuse a module in which a multi-shot handler can copy a one-shot token.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Raises
    ------
    KernelError
        With code ``qiec-linearity``, naming the first violation.
    """
    violations = module_linearity(module)
    if violations:
        raise KernelError(violations[0].message(), "qiec-linearity")


def _recheck_bodies(
    module: QiecModule, registry: KernelRegistry
) -> tuple[HoleObservation, ...]:
    """Recheck every handler row and computation body of a module.

    A body that contains a typed hole is checked with an observer
    installed, so the one inference of the recheck also reports each hole
    with the context it is checked in; `hole_observations` reads them.

    Parameters
    ----------
    module : QiecModule
        The module.
    registry : KernelRegistry
        The registry resolved from its declarations.

    Returns
    -------
    tuple[HoleObservation, ...]
        Each typed hole the recheck met, in the order it met them, with
        the computation it is in.

    Raises
    ------
    KernelError
        If a row or a body names an unknown instance, a body fails to check,
        or its inferred type does not conform to the declared one.
    """
    instance_interfaces = {
        instance.entry.instance: instance.entry.effect for instance in module.instances
    }
    observations: list[HoleObservation] = []
    recording = RecordingRegistry(registry)
    for handler in module.handlers:
        _validate_effect_instances(
            handler.introduced,
            instance_interfaces,
            subject=f"handler {handler.name!r}",
            module=module.module,
            source_protocol=module.source_protocol,
        )
    for computation in module.computations:
        with reuse_witnessed(computation.name, computation):
            # A term guard's captured families are checked as families of the
            # module, each under its own telescope; the computation's own scope
            # covers its signature and body.
            _validate_named_static_scope(
                (computation.parameters, computation.type, computation.body),
                computation.telescope,
            )
            registry.validate_computation_type(computation.type)
            _validate_effect_instances(
                computation.type.effects,
                instance_interfaces,
                subject=f"declared row of computation {computation.name!r}",
                module=module.module,
                source_protocol=module.source_protocol,
            )
            _validate_effect_instances(
                computation.body,
                instance_interfaces,
                subject=f"body of computation {computation.name!r}",
                module=module.module,
                source_protocol=module.source_protocol,
            )
            for parameter in computation.parameters:
                registry.validate_type(parameter.type)
            check_tunneling(
                computation.type,
                computation.parameters,
                computation.body,
                subject=f"computation {computation.name!r}",
            )
            holed = bool(holes_in(computation.body))
            if holed:

                def observe(
                    hole: HoleValue,
                    context: CheckContext,
                    owner: str = computation.name,
                ) -> None:
                    """Record one hole the recheck met.

                    Parameters
                    ----------
                    hole : HoleValue
                        The hole.
                    context : CheckContext
                        The context it is checked in.
                    owner : str
                        The computation it is in.
                    """
                    observations.append((owner, hole, context))

                token = HOLE_OBSERVER.set(observe)
                try:
                    actual = _infer_named_body(computation, registry)
                finally:
                    HOLE_OBSERVER.reset(token)
            elif rechecked_alike(computation, registry):
                continue
            else:
                recording.restart()
                actual = _infer_named_body(computation, recording.registry)
            expected = computation.type
            description = "type"
            if isinstance(computation, _WeakenedComputation):
                expected = expected.with_(effects=computation.body_effects)
                description = "body type"
                conforms = actual == expected
            else:
                conforms = computation_type_conforms(actual, expected)
            if not conforms:
                raise KernelError(
                    phrase(
                        f"computation {computation.name!r} has type ",
                        mention_static(actual.result),
                        " ",
                        mention_row(actual.effects, registry.instance_names),
                        f", not declared {description} ",
                        mention_static(expected.result),
                        " ",
                        mention_row(expected.effects, registry.instance_names),
                    ),
                    # A result that conforms leaves the row as what differs.
                    "qiec-row"
                    if computation_type_conforms(
                        actual.with_(effects=expected.effects), expected
                    )
                    else "qiec-type",
                    expected=expected.result,
                    actual=actual.result,
                )
            if not holed:
                recording.keep(computation)
    return tuple(observations)


def hole_observations(module: QiecModule) -> tuple[HoleObservation, ...]:
    """The typed holes of a module's bodies, as its recheck met them.

    The recheck of `validate_module` infers every body once; the holes it
    meets there are the module's goals, so reading them costs no further
    inference.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    tuple[HoleObservation, ...]
        Each hole occurrence with its computation and the context it is
        checked in, in the order the recheck met them.

    Raises
    ------
    KernelError
        If the module does not check.
    """
    validate_module(module)
    return module.__dict__[_RECHECKED]


def instance_names(module: QiecModule) -> dict[EffectInstanceId, str]:
    """The source name of each lexical instance of a module.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    dict[EffectInstanceId, str]
        Instance identity to its declared name.
    """
    return {instance.entry.instance: instance.name for instance in module.instances}


def render_computation_type(
    type_: ComputationType, names: Mapping[EffectInstanceId, str] | None = None
) -> str:
    """Render a computation type as its result and row.

    Parameters
    ----------
    type_ : ComputationType
        The type.
    names : Mapping[EffectInstanceId, str] | None
        The source name of each lexical instance, for the row.

    Returns
    -------
    str
        ``Result !{row}``.
    """
    return (
        f"{render_named_static(type_.result, names)} {render_row(type_.effects, names)}"
    )


def inferred_computation_type(
    module: QiecModule, registry: KernelRegistry, name: str
) -> ComputationType:
    """The type a named computation's body has, as the checker infers it.

    Parameters
    ----------
    module : QiecModule
        The module, already validated.
    registry : KernelRegistry
        The registry `validate_module` resolved for it.
    name : str
        The computation's name.

    Returns
    -------
    ComputationType
        The inferred result type and the row the body performs, which the
        declared row may widen.

    Raises
    ------
    KeyError
        If the module has no computation of that name.
    """
    computation = next(
        (item for item in module.computations if item.name == name), None
    )
    if computation is None:
        raise KeyError(f"module {module.module!r} has no computation {name!r}")
    return _infer_named_body(computation, registry)


def _infer_named_body(
    computation: NamedComputation, registry: KernelRegistry
) -> ComputationType:
    """Infer the body in the computation's value-parameter scope.

    Parameters
    ----------
    computation
        The body and the value parameters in scope.
    registry
        The checked module declarations, including nominal calling types.

    Returns
    -------
    ComputationType
        The inferred result and outstanding effect row.

    Raises
    ------
    KernelError
        If the body is ill-typed. The message names the computation, since a
        module read from its wire form may carry no source position.
    """
    context = CheckContext().with_rows(signature_row_theory(computation))
    for parameter in computation.parameters:
        context = context.extend(parameter)
    try:
        return infer_computation(computation.body, registry, context)
    except KernelError as error:
        raise KernelError(
            phrase(
                "in computation ",
                mention_name(computation.name, quoted=True),
                ": ",
                error.message if error.phrase is None else error.phrase,
            ),
            error.code,
            expected=error.expected,
            actual=error.actual,
            operand=error.operand,
            argument=error.argument,
        ) from error


def _rows_in(type_: TypeExpr) -> tuple[TypeRow, ...]:
    """Every row written in a type, at any depth.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    tuple[TypeRow, ...]
        The rows of its record and variant types, outermost first.
    """
    found: list[TypeRow] = []
    pending: list[object] = [type_]
    while pending:
        item = pending.pop()
        row = row_of(item) if isinstance(item, RecordType | VariantType) else None
        if row is not None:
            found.append(row)
            pending.extend(field.type for field in row.fields)
        elif isinstance(item, FunctionType):
            pending.extend((item.parameter, item.result))
        elif isinstance(item, TypeApplication):
            pending.extend(item.arguments)
    return tuple(found)


def row_theory(
    types: tuple[TypeExpr, ...], predicates: tuple[RowPredicate, ...]
) -> RowTheory:
    """The row theory a signature's types and predicates give a body.

    Parameters
    ----------
    types : tuple[TypeExpr, ...]
        The parameter types and the result type.
    predicates : tuple[RowPredicate, ...]
        The stated predicates.

    Returns
    -------
    RowTheory
        The predicates, and the absences the types prove: a parameter of
        type ``{a : T | r}`` proves that ``r`` lacks ``a``.
    """
    rows = [row for type_ in types for row in _rows_in(type_)]
    return RowTheory().extended(predicates, rows)


def signature_row_theory(computation: NamedComputation) -> RowTheory:
    """The row theory a computation's body is checked under.

    Parameters
    ----------
    computation : NamedComputation
        The computation.

    Returns
    -------
    RowTheory
        Its stated predicates, and the absences its parameter and result
        types prove.
    """
    return row_theory(
        (
            *(parameter.type for parameter in computation.parameters),
            computation.type.result,
        ),
        computation.predicates,
    )


def computation_type_conforms(
    actual: ComputationType,
    declared: ComputationType,
) -> bool:
    """Check exact rows or sound weakening into an explicitly open row.

    An inferred open tail can inhabit a declared open row only when it proves
    every absence guaranteed by the declaration. Row-variable names and IDs
    are lexical identities, so conformance compares their constraints rather
    than treating unrelated tails as identical.

    Parameters
    ----------
    actual : ComputationType
        The type inferred from the body.
    declared : ComputationType
        The type the declaration states.

    Returns
    -------
    bool
        True when the body's type inhabits the declaration. The result
        types must be equal; the rows may differ only by the inferred row
        being weakened into a declared open one that it proves every
        absence of.
    """

    if actual.result != declared.result:
        return False
    if declared.effects.tail is None:
        return actual.effects == declared.effects
    actual_entries = {entry.instance: entry.effect for entry in actual.effects.entries}
    declared_entries = {
        entry.instance: entry.effect for entry in declared.effects.entries
    }
    for instance, effect in actual_entries.items():
        expected = declared_entries.get(instance)
        if expected is not None:
            if expected != effect:
                return False
            continue
        if declared.effects.tail.proves_lacks(instance):
            return False
    if actual.effects.tail is None:
        return True
    forbidden = set(declared.effects.tail.lacks) - set(declared_entries)
    if any(instance in actual_entries for instance in forbidden):
        return False
    if any(not actual.effects.tail.proves_lacks(instance) for instance in forbidden):
        return False
    return True


def _validate_effect_instances(
    value: object,
    interfaces: dict[EffectInstanceId, EffectRef],
    *,
    subject: str,
    module: str,
    source_protocol: str,
) -> None:
    """Validate every concrete lexical instance in a module-owned object.

    Parameters
    ----------
    value : object
        The module-owned object to walk.
    interfaces : dict[EffectInstanceId, EffectRef]
        Module-level instances and the interfaces they implement.
    subject : str
        What is being validated, named in any diagnostic.
    module : str
        The module's name, which request provenance must match.
    source_protocol : str
        The source protocol, which request provenance must match.

    Raises
    ------
    KernelError
        If an instance is undeclared, if an entry assigns it the wrong
        interface, or if a request carries provenance from another module
        or another source protocol.

    Notes
    -----
    Instances come from two places. A module-level `instance` declaration
    is visible throughout, and a `NewInstance` allocation is visible only
    inside its own body. The walk therefore carries a scope: entering an
    allocation adds its instance, and leaving it drops the instance
    again, so a reference outside is the undeclared-instance error it
    should be.
    """

    def require(
        instance: EffectInstanceId,
        scope: dict[EffectInstanceId, EffectRef],
        effect: EffectRef | None = None,
    ) -> None:
        """Require one instance to be in scope, and to match its interface.

        Parameters
        ----------
        instance : EffectInstanceId
            The instance referred to.
        scope : dict[EffectInstanceId, EffectRef]
            Locally allocated instances currently visible.
        effect : EffectRef or None
            The interface the reference claims, when it carries one.

        Raises
        ------
        KernelError
            If the instance is neither locally allocated nor declared at
            module level, or the claimed interface disagrees.
        """
        declared = scope.get(instance, interfaces.get(instance))
        if declared is None:
            raise KernelError(
                f"{subject} uses an undeclared lexical effect instance", "qiec-unbound"
            )
        if effect is not None and declared != effect:
            raise KernelError(
                f"{subject} assigns the wrong interface to a lexical effect instance",
                "qiec-row",
            )

    pending: list[tuple[object, dict[EffectInstanceId, EffectRef]]] = [(value, {})]
    while pending:
        node, scope = pending.pop()
        if isinstance(node, NewInstance):
            pending.append((node.body, {**scope, node.instance: node.effect}))
            pending.append((node.effect, scope))
            continue
        if isinstance(node, EffectRow):
            for entry in node.entries:
                require(entry.instance, scope, entry.effect)
            if node.tail is not None:
                for instance in node.tail.lacks:
                    require(instance, scope)
            continue
        if isinstance(node, EffectRequest):
            require(node.instance, scope, node.effect)
            if not isinstance(node.origin, SiteProvenance):
                raise KernelError(
                    f"{subject} has malformed request provenance", "qiec-malformed"
                )
            request_origin = node.origin.origin
            if not isinstance(request_origin, SourceOrigin):
                raise KernelError(
                    f"{subject} has malformed request provenance", "qiec-malformed"
                )
            if request_origin.module != module:
                raise KernelError(
                    f"{subject} has request provenance from another QIEC module",
                    "qiec-malformed",
                )
            if request_origin.source_protocol != source_protocol:
                raise KernelError(
                    f"{subject} has request provenance from another source protocol",
                    "qiec-malformed",
                )
        elif isinstance(node, Handle):
            require(node.instance, scope)
        elif isinstance(node, ApplyPure | CallAddress | InstanceAddress):
            if (
                node.origin.module != module
                or node.origin.source_protocol != source_protocol
            ):
                raise KernelError(
                    f"{subject} has incompatible trace address provenance",
                    "qiec-malformed",
                )
        for child in reversed(_children(node)):
            pending.append((child, scope))


def _validate_closed_effect_instance(instance: NamedEffectInstance) -> None:
    """Require module-level effect applications to be fully closed.

    A module-level instance is visible everywhere, so its interface
    application cannot mention a variable: there is no binder in scope at
    module level for one to refer to.

    Parameters
    ----------
    instance : NamedEffectInstance
        The declared instance to check.

    Raises
    ------
    KernelError
        If the application contains any static variable, whether a free
        named one or a rigid branch skolem that escaped.
    """

    pending: list[object] = [instance.entry.effect.arguments]
    while pending:
        node = pending.pop()
        if isinstance(node, (TypeVariable, IndexVariable, EffectVariable)):
            identity = "identity-bearing" if node.identity is not None else "free named"
            raise KernelError(
                f"module-level effect instance {instance.name!r} contains an "
                f"{identity} static variable {node.name!r}",
                "qiec-unbound" if node.identity is None else "qiec-skolem-escape",
            )
        pending.extend(reversed(_children(node)))


def _validate_index_sorts(module: QiecModule) -> None:
    """Require every embedded user index sort to name its module declaration.

    A sort's constructors are part of its identity, so an embedded copy
    that disagrees with the declaration would make coverage checking
    answer against a different datatype than the one declared.

    Parameters
    ----------
    module : QiecModule
        The module to walk.

    Raises
    ------
    KernelError
        If an embedded sort is undeclared, or disagrees with the
        declaration of the same name.
    """

    declared = {sort.name: sort for sort in module.index_sorts}

    pending: list[object] = [
        module.families,
        module.constructors,
        module.effects,
        module.instances,
        module.handlers,
        module.computations,
    ]
    # A term shares its parts, and a part once checked checks everywhere, so
    # each is read at its first place. The parts read are held, so that no
    # other part takes the identity of one that is gone.
    seen: dict[int, object] = {}
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen[id(node)] = node
        if isinstance(node, DeductionLinearGoal):
            # The nested presentation has its own checked lexical index
            # sorts. The operation exchanges only ordinary outer types.
            continue
        if isinstance(
            node,
            DeductionOutcomes
            | DeductionBooleanChart
            | DeductionWitness
            | DeductionQuotient,
        ):
            # Its rule presentation validates a separate module of index
            # sorts and can have nominal sorts named by another scope.
            # The item type is the part supplied by this outer module.
            pending.append(node.item_type)
            continue
        if isinstance(node, UserIndexSort):
            expected = declared.get(node.name)
            if expected is None:
                raise KernelError(
                    f"undeclared user index sort {node.name!r}", "qiec-unbound"
                )
            if node != expected:
                raise KernelError(
                    f"embedded index sort {node.name!r} disagrees with its declaration",
                    "qiec-index",
                )
            continue
        pending.extend(reversed(_children(node)))


def _validate_named_static_scope(value: object, telescope: Telescope) -> None:
    """Reject source variables not introduced by a computation telescope.

    Parameters
    ----------
    value : object
        The declaration to walk.
    telescope : Telescope
        The binders the declaration introduces.

    Raises
    ------
    KernelError
        If a free named variable is not bound by the telescope, or is
        bound at a different kind or sort than it is used at, or the
        size of an abstract family is not a ``Nat``. Such a size is a
        constant of the declaration, which no telescope binds.
    """

    def bindings(
        scope: Telescope,
    ) -> tuple[
        dict[str, TypeBinder],
        dict[str, IndexBinder],
        dict[str, EffectBinder],
    ]:
        """Split a telescope into its three namespaces.

        Parameters
        ----------
        scope : Telescope
            The binders to index.

        Returns
        -------
        tuple[dict[str, TypeBinder], dict[str, IndexBinder], dict[str, EffectBinder]]
            Name-keyed maps of the type, index, and effect binders. The
            namespaces are disjoint, so a name appears in at most one.
        """
        return (
            {binder.name: binder for binder in scope if isinstance(binder, TypeBinder)},
            {
                binder.name: binder
                for binder in scope
                if isinstance(binder, IndexBinder)
            },
            {
                binder.name: binder
                for binder in scope
                if isinstance(binder, EffectBinder)
            },
        )

    pending: list[tuple[HeldValue, _BinderMaps]] = [(value, bindings(telescope))]
    while pending:
        node, (type_binders, index_binders, effect_binders) = pending.pop()
        if isinstance(node, TypeVariable) and node.identity is None:
            binder = type_binders.get(node.name)
            if binder is None:
                raise KernelError(
                    f"unbound type variable {node.name!r}", "qiec-unbound"
                )
            if binder.kind != node.kind:
                raise KernelError(
                    f"type variable {node.name!r} has another kind than its binder",
                    "qiec-kind",
                )
            continue
        if isinstance(node, IndexVariable) and node.size_of is not None:
            if node.sort != NAT:
                raise KernelError(f"the size {node.name!r} is not a Nat", "qiec-index")
            continue
        if isinstance(node, IndexVariable) and node.identity is None:
            index_binder = index_binders.get(node.name)
            if index_binder is None:
                raise KernelError(
                    f"unbound index variable {node.name!r}", "qiec-unbound"
                )
            if index_binder.sort != node.sort:
                raise KernelError(
                    f"index variable {node.name!r} has another sort than its binder",
                    "qiec-index",
                )
            continue
        if isinstance(node, EffectVariable) and node.identity is None:
            if node.name not in effect_binders:
                raise KernelError(
                    f"unbound effect variable {node.name!r}", "qiec-unbound"
                )
            continue
        if isinstance(node, CaseMotive):
            nested_types = dict(type_binders)
            nested_indices = dict(index_binders)
            nested_effects = dict(effect_binders)
            for motive_binder in node.indices:
                if isinstance(motive_binder, TypeBinder):
                    nested_types[motive_binder.name] = motive_binder
                elif isinstance(motive_binder, IndexBinder):
                    nested_indices[motive_binder.name] = motive_binder
                else:
                    nested_effects[motive_binder.name] = motive_binder
            pending.append(
                (node.result_type, (nested_types, nested_indices, nested_effects))
            )
            continue
        scope = (type_binders, index_binders, effect_binders)
        for child in reversed(_children(node)):
            pending.append((child, scope))


__all__ = [
    "NamedComputation",
    "NamedEffectInstance",
    "QiecModule",
    "called_computations",
    "computation_type_conforms",
    "inferred_computation_type",
    "module_linearity",
    "program_computations",
    "reachable_computations",
    "instance_names",
    "render_computation_type",
    "require_control_flow_linearity",
    "validate_module",
]
