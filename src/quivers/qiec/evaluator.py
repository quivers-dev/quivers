"""Small-step reference evaluator for the Quivers Indexed Effect Core.

The evaluator is deliberately an interpreter, not an optimized execution
engine.  It gives ``Return``, ``Bind``, ``Perform``, and ``Handle`` one
operational meaning against which lowerings and backend runtimes can be tested.
Dense sums of products may use a Torch contraction with the same checked axes.
Core terms remain serializable: host values and executable handler clauses live
only in :class:`RuntimeAttachments` and are addressed by stable QIEC IDs.

Every number the machine computes is a tensor of the run's
`quivers.qiec.numbers.NumberDomain`, so a value keeps the gradient of everything it was computed
from, through calls, recursion and handler clauses; a number is read as a host value only where a
branch, an index into structured values, or an item key needs a discrete one.

Handlers are lexical and deep.  A resumption reinstalls the matched handler and
every inner continuation frame, whereas a handler clause is evaluated only in
the outer context.  This distinction is easiest to make explicit with the CEK
machine below: handling an operation splits the continuation at its matching
handler boundary.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import cached_property, lru_cache
from types import MappingProxyType
from collections import ChainMap, OrderedDict
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, cast

import didactic.api as dx
import torch

from quivers._instances import InstanceTable
from quivers._lazy import lazy_module
from quivers._domain_errors import ParameterDomainError
from quivers._parameter_domains import demand_parameters
from quivers.qiec.handler_instances import instantiate_handler
from quivers._positions import (
    branch,
    demand,
    depends_on_enclosing,
    depends_on_position,
    evaluating,
    map_position_values,
    reject_unless,
)
from quivers._values import HeldValue, OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.qiec.bijectors import BijectorEntry, bijector_entry
from quivers.qiec.declared_bijectors import declared_bijector_table
from quivers.qiec.host_bijectors import HostBijector
from quivers.qiec._models import QiecModel
from quivers.qiec._pure_application import (
    _RecordLayouts,
    _address_inert,
    _product_application,
    _record_layouts,
)
from quivers.qiec._tensor_contraction import dense_contraction
from quivers.qiec._tensor_operands import (
    dense_axis_reduction,
    dense_floating_tensor,
    dense_pointwise_gather,
    dense_row_gather_operands,
    dense_slice,
)
from quivers.qiec.effects import (
    EMPTY_ROW,
    EffectRequest,
    HandlerDef,
    ResumptionGrade,
    ResumptionInterval,
    _has_resumption_interval,
)
from quivers.qiec.index_sort_types import static_element
from quivers.qiec.identifiers import (
    AttachmentId,
    ComputationId,
    ConstructorId,
    DynamicAddressFrame,
    EffectInstanceId,
    HandlerId,
    OperationId,
    SiteId,
    SourceOrigin,
    _CLAUSE_SCOPE,
    _RETURN_SCOPE,
    _clause_address,
)
from quivers.qiec.holes import holes_in
from quivers.qiec.terms import (
    Apply,
    FieldProjection,
    FromOrdinal,
    StaticElement,
    Ordinal,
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
    RecursiveBinding,
    SumCase,
    SumInjection,
    VariantCase,
    VariantEmbed,
    VariantInjection,
    VariantSplit,
    ApplyPure,
    AttachmentRef,
    Bind,
    Call,
    CallAddress,
    Case,
    CaseBranch,
    Computation,
    ConstructorValue,
    DistributionValue,
    EvidenceValue,
    Handle,
    HandlerClauseAddress,
    HandlerReturnAddress,
    If,
    InstanceAddress,
    LiteralValue,
    Local,
    LogDensity,
    LogMass,
    ConditionalValue,
    Mask,
    NewInstance,
    Perform,
    PrimitiveApplication,
    Projection,
    Resume,
    Return,
    ParameterName,
    SiteValue,
    WithTraceAddresses,
    TransportValue,
    TensorValue,
    TupleValue,
    PlateAxis,
    Gather,
    WeightSum,
    SegmentSum,
    KernelMatrix,
    DirectedTreeLogPartition,
    DppLogProb,
    AffineMap,
    TableMap,
    SCALE_FLOOR,
    Reduction,
    Rowwise,
    TensorKernel,
    BijectorValue,
    Comprehension,
    LetBinding,
    LetValue,
    Value,
    Var,
)
from quivers.qiec._distribution_axes import distribution_axes
from quivers.qiec.axes import (
    ElementTree,
    abstract_alphabets,
    axis_cardinality,
    constructor_field_types,
    element_at,
    element_ordinal,
    family_of,
    product_components,
)
from quivers.qiec.canonical import sampled_element, tensor_shape
from quivers.core.algebras import LOG_PROB
from quivers.core._directed_tree import directed_tree_log_partition
from quivers.core._dpp import dpp_log_prob
from quivers.core._projective import projective_tree_partition
from quivers.qiec.distributions import (
    DistributionBackend,
    RuntimeDistribution,
    distribution_backend,
)
from quivers.qiec.families import FAMILIES, DistributionFamily, family
from quivers.qiec.declared_families import DeclaredFamily
from quivers.qiec.declared_runtime import DeclaredFamilyBackend, declared_family_table
from quivers.qiec.elimination import free_locals, nodes
from quivers.qiec.scope import Scope
from quivers.qiec.tabulation import (
    SlicedSelection,
    builds_distributions,
    comprehension_axes,
    has_conditional,
    hoist_tables,
    reads,
    slice_selections,
    total_pointwise_scalar,
)
from quivers.qiec.numbers import (
    _holds_structured_values,
    NumberDomain,
    PositionDependentControl,
    decide,
    discrete_key,
    host_index,
    machine_value,
    number_kind,
    static_shape,
)
from quivers.qiec.kernel_application import host_options, kernel_spec, run_kernel
from quivers.qiec.kernel_functions import KernelFunction, StructureValue
from quivers.qiec.primitives import IMPLEMENTATIONS
from quivers.qiec.tensor_kernels import KernelAbort, KernelOperand
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_computation,
    substitute_type,
)
from quivers.qiec.checking import CheckContext, KernelRegistry, infer_computation
from quivers.qiec.module import (
    NamedComputation,
    QiecModule,
    _children,
    _return_observes_address,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    fin_extent,
    sum_summands,
    render_axis,
    EffectVariable,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    RecordType,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    UNIT,
    VariantType,
)

if TYPE_CHECKING:
    from quivers.qiec import _tensor_compile, _traversal_batching
else:
    # a traversal of relation queries reads the runtime values defined
    # here, so the batcher loads once this module has
    _tensor_compile = lazy_module("quivers.qiec._tensor_compile")
    _traversal_batching = lazy_module("quivers.qiec._traversal_batching")


@lru_cache(maxsize=256)
def _instantiate_branch(
    branch: CaseBranch, arguments: tuple[StaticArgument, ...]
) -> tuple[tuple[Local, ...], Computation]:
    """Specialize a selected branch at its constructor's local arguments.

    Parameters
    ----------
    branch
        The branch whose constructor matched.
    arguments
        The actual constructor arguments after the family's parameters.

    Returns
    -------
    tuple of tuple of Local and Computation
        The field binders and body with the same static substitution.

    Raises
    ------
    EvaluationError
        If an unchecked branch does not bind rigid static variables.
    """
    bindings = []
    for variable, argument in zip(branch.static_arguments, arguments, strict=True):
        if (
            not isinstance(variable, TypeVariable | IndexVariable | EffectVariable)
            or variable.identity is None
        ):
            raise EvaluationError(
                "a checked case branch must bind rigid static variables"
            )
        bindings.append((variable.identity, argument))
    substitution = StaticSubstitution(rigid=tuple(bindings))
    fields = tuple(
        field.with_(type=substitute_type(field.type, substitution))
        for field in branch.fields
    )
    return fields, substitute_computation(branch.body, substitution)


@lru_cache(maxsize=256)
def _instantiate_computation(
    callee: NamedComputation, arguments: tuple[StaticArgument, ...]
) -> tuple[tuple[Local, ...], Computation]:
    """Reuse the immutable graph for one complete static instantiation.

    Parameters
    ----------
    callee : NamedComputation
        The complete declaration, including its body and telescope.
    arguments : tuple[StaticArgument, ...]
        Static arguments supplied by the call.

    Returns
    -------
    tuple[tuple[Local, ...], Computation]
        Instantiated parameters and body. No runtime bindings or handler
        state enter this bounded cache.

    Raises
    ------
    TypeError
        If a static argument has the wrong kind.
    ValueError
        If the arguments do not instantiate the telescope.
    """
    substitution = instantiate_telescope(callee.telescope, arguments)
    if not callee.telescope:
        return callee.parameters, callee.body
    parameters = tuple(
        Local(name=parameter.name, type=substitute_type(parameter.type, substitution))
        for parameter in callee.parameters
    )
    return parameters, substitute_computation(callee.body, substitution)


type RuntimeValidator = Callable[[object], bool | None]
"""A predicate a host value must pass to inhabit a QIEC type.

It returns ``False`` to reject the value; ``True`` or ``None`` accepts it.
"""

type OperationClause = Callable[
    ["RuntimeRequest", "Resumption", "ClauseContext"],
    object,
]
"""A host implementation of one handler operation clause.

It receives the request, the delimited continuation, and the clause's
runtime services, and returns the clause's answer, a :class:`Forward`, or a
:class:`TailResume`.
"""

type ReturnClause = Callable[[object, "ClauseContext"], object]
"""A host implementation of a handler's return clause.

It receives the handled computation's final value and the clause's runtime
services, and returns the handler's answer.
"""

type ResponseHook = Callable[[object], object]
"""A callback applied to the reply a forwarded request receives.

It returns the value the resumed computation receives in place of the reply.
"""

type EvaluationTraceHook = Callable[[str, Mapping[str, object]], None]
"""A callback receiving each evaluator event's name and detail mapping."""


def _site_name(origin: SourceOrigin) -> str | None:
    """The draw or observation a term of a program belongs to.

    Parameters
    ----------
    origin : SourceOrigin
        The term's origin.

    Returns
    -------
    str | None
        The site's name, or ``None`` for a term outside every site.
    """
    path = origin.structural_path
    if "sites" not in path[:-1]:
        return None
    return str(path[path.index("sites") + 1]) or None


class EvaluationError(RuntimeError):
    """Base class for failures at the typed-core/runtime boundary."""


class KernelFailure(EvaluationError):
    """A tensor kernel has no value for its input, or cannot run in the domain.

    Parameters
    ----------
    code : str
        The kernel's stable failure code, such as
        ``linalg:singular-system``, which a run reports as its failure code.
    message : str
        What failed.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class MissingAttachmentError(EvaluationError):
    """A stable runtime reference has no value or handler attachment."""


class RuntimeTypeMismatch(EvaluationError):
    """A host result failed the validator for its QIEC result type."""


class FuelExhaustedError(EvaluationError):
    """The step budget ran out before the computation finished.

    General recursion is allowed to diverge, so a budget is the only way a
    caller can bound a run. Exhaustion is reported as an ordinary evaluation
    failure rather than a host recursion error, which the machine's explicit
    stack never raises.

    Parameters
    ----------
    steps
        The budget that was exhausted; kept on the error as ``steps``.
    """

    def __init__(self, steps: int) -> None:
        super().__init__(f"QIEC evaluation exceeded its budget of {steps} steps")
        self.steps = steps


class UnknownComputationError(EvaluationError):
    """A call names a computation the evaluator was not given a body for."""


class UnhandledEffectError(EvaluationError):
    """No enclosing lexical handler accepts an effect request.

    Parameters
    ----------
    request
        The request nothing handled; kept on the error as ``request``.
    """

    def __init__(self, request: EffectRequest) -> None:
        super().__init__(
            "unhandled QIEC operation "
            f"{request.operation} on instance {request.instance}"
        )
        self.request = request


class InvalidHandlerError(EvaluationError):
    """A runtime handler contradicts its checked structural signature."""


class UnusedObservationsError(InvalidHandlerError):
    """A run was given values for sites it never reached.

    Parameters
    ----------
    names
        The keys of the unused values, in the order reported.
    """

    def __init__(self, names: tuple[Hashable, ...]) -> None:
        rendered = ", ".join(repr(name) for name in names)
        super().__init__(f"unused observations: {rendered}")
        self.names = names


class HandlerManifest(QiecModel):
    """Immutable checked handler definitions accepted by an evaluator.

    Construct this from a :class:`KernelRegistry` after its declarations have
    passed kernel registration.  Runtime clause objects are then accepted only
    when their complete structural definitions equal the manifest entry, not
    merely when their stable IDs collide.

    Parameters
    ----------
    definitions
        The checked handler definitions by identity.
    """

    definitions: Mapping[HandlerId, HandlerDef] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )

    @classmethod
    def from_registry(cls, registry: KernelRegistry) -> HandlerManifest:
        """Build a manifest from a checked registry.

        Parameters
        ----------
        registry : KernelRegistry
            A registry whose handlers have already been checked.

        Returns
        -------
        HandlerManifest
            A manifest over those handlers.
        """
        return cls(definitions=registry.handlers)


class ResumptionUsageError(EvaluationError):
    """A handler clause used its resumption outside the declared grade."""


class NonDuplicableContinuationError(ResumptionUsageError):
    """An unrestricted clause captured state that cannot safely be copied."""


def _runtime_field_value(value: HeldValue) -> HeldValue:
    """Key immutable runtime data by value and live host objects by identity.

    Parameters
    ----------
    value
        One evaluated constructor field, possibly a tuple or nested model.

    Returns
    -------
    HeldValue
        An immutable comparison value retaining nested models as children.
    """
    if isinstance(value, (ValueModel, dx.Model, str, bytes, bool, int, float, complex)):
        return value
    if value is None:
        return None
    if isinstance(value, torch.Tensor) and not value.is_floating_point():
        # An integer or truth value is discrete data and keys an item.
        return discrete_key(value)
    if isinstance(value, tuple):
        return tuple(_runtime_field_value(item) for item in value)
    return (type(value), id(value))


def _immutable_parts(value: HeldValue) -> tuple[HeldValue, ...] | None:
    """The parts of a machine value that is immutable apart from them.

    A tuple, frozen set, constructor value, record, variant, closure and
    law value (a distribution, whose argument mapping is frozen when it is
    constructed) are never mutated once built, so they share a part with
    every copy exactly when the part itself is shared. A law's backend is
    not one of its parts: it is the run's service for sampling and
    scoring, shared by every law of the run and drawing from the generator
    each call passes it. Whether such a value may be copied, for instance
    into each shot of a multi-shot resumption, is therefore whether its
    parts may.

    Parameters
    ----------
    value : HeldValue
        A machine value.

    Returns
    -------
    tuple[HeldValue, ...] | None
        Its parts, or None for a value that is not an immutable aggregate.
    """
    if isinstance(value, (tuple, frozenset)):
        return tuple(value)
    if isinstance(value, RuntimeConstructor):
        return value.fields
    if isinstance(value, RuntimeRecord):
        return value.values
    if isinstance(value, RuntimeVariant | RuntimeInjection):
        return (value.payload,)
    if isinstance(value, RuntimeClosure):
        # Group members rebuild their closures from the same bindings.
        # Visiting bindings() would recursively recreate the group.
        return tuple(item for _, item in _closure_captures(value))
    if isinstance(value, RuntimeDistribution):
        return tuple(value.arguments.values())
    return None


class RuntimeConstructor(QiecModel):
    """Erased runtime representation of a checked constructor value.

    Constructor metadata, scalar fields, tuples, nested models, and tensors
    of integers or truth values compare by value. Real tensors and live host
    objects retain identity, so a gradient is never merged.

    Parameters
    ----------
    constructor
        The constructor's stable identity.
    static_arguments
        The constructor's telescope instantiation, as evaluated static data.
    fields
        The evaluated field values, in declaration order.
    result_type
        The family type the value inhabits.
    """

    constructor: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    static_arguments: tuple[StaticArgument, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    fields: tuple[HeldValue, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Compare constructor data without recursively traversing child models.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            Local keys and children traversed by the model's explicit stack.
        """
        return self._comparison_key(
            self.constructor,
            self.static_arguments,
            self.result_type,
            tuple(_runtime_field_value(value) for value in self.fields),
        )


class RuntimeRecord(QiecModel):
    """Erased runtime representation of a record value.

    Parameters
    ----------
    labels
        The field labels, in canonical order.
    values
        The field values, aligned with ``labels``.
    """

    labels: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    values: tuple[HeldValue, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Compare record data as constructor data is compared.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            Local keys and children traversed by the model's explicit stack.
        """
        return self._comparison_key(
            self.labels, tuple(_runtime_field_value(value) for value in self.values)
        )

    def field(self, label: str) -> HeldValue:
        """The value of one field.

        Parameters
        ----------
        label : str
            The field's label.

        Returns
        -------
        HeldValue
            Its value.

        Raises
        ------
        EvaluationError
            If the record has no such field.
        """
        try:
            return self.values[self.labels.index(label)]
        except ValueError as error:
            raise EvaluationError(f"a record has no field {label!r}") from error


class RuntimeVariant(QiecModel):
    """Erased runtime representation of a variant value.

    Parameters
    ----------
    label
        The alternative.
    payload
        The value the alternative carries.
    """

    label: str
    payload: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Compare variant data as constructor data is compared.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            Local keys and children traversed by the model's explicit stack.
        """
        return self._comparison_key(self.label, _runtime_field_value(self.payload))


class RuntimeInjection(QiecModel):
    """Erased runtime representation of an element of a positional sum.

    Parameters
    ----------
    position
        The summand, counted from zero in the sum's written order.
    payload
        The element of that summand.
    """

    position: int
    payload: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Compare sum elements as constructor data is compared.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            Local keys and children traversed by the model's explicit stack.
        """
        return self._comparison_key(self.position, _runtime_field_value(self.payload))


class RuntimeClosure(QiecModel):
    """A function value: its code and the bindings it captured.

    Parameters
    ----------
    function
        The function's code.
    environment
        The bindings in scope where the function was built.
    group
        The local definitions the function belongs to, which its body sees
        as closures over the same environment; empty for a function that
        is not locally recursive.
    """

    function: Lambda = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    group: tuple[RecursiveBinding, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def bindings(self) -> Scope[Local, HeldValue]:
        """The bindings the function's body runs under, before its argument.

        Returns
        -------
        Scope[Local, HeldValue]
            The captured environment, with each definition of the group
            bound to its closure.
        """
        scope: Scope[Local, HeldValue] = Scope.of(self.environment)
        return scope.extend(
            (
                binding.binder,
                RuntimeClosure(
                    function=binding.function,
                    environment=self.environment,
                    group=self.group,
                ),
            )
            for binding in self.group
        )


class HoleClosure(QiecModel):
    """A typed hole as the machine holds it: the hole and its bindings.

    Evaluating a hole builds its closure instead of a value. The closure
    flows wherever a value may flow without being inspected (into a
    binding, a field, an argument, a result); a step that must inspect it
    stops the run with an indeterminate result. Filling the hole evaluates
    the filling under ``environment``, the bindings in scope where the hole
    was reached, so a filling may mention the locals the hole could see.

    Parameters
    ----------
    hole
        The hole term reached.
    environment
        The bindings in scope where it was reached.
    """

    hole: HoleValue = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class _HoleNeeded(BaseException):
    """A step needs the value of a hole that has no filling.

    A ``BaseException`` for the reason `_HostUnwind` is one: host code
    between the step and the machine must not catch it.

    Parameters
    ----------
    closure : HoleClosure
        The hole whose value is needed, with its bindings.
    """

    def __init__(self, closure: HoleClosure) -> None:
        super().__init__(f"hole ?{closure.hole.name} is needed")
        self.closure = closure


class _HoleNeededInHost(BaseException):
    """A hole was needed inside a run nested in host code.

    A foreign handler clause is Python; its frames cannot be captured, so a
    hole needed beneath one stops the outermost run without a suspension.

    Parameters
    ----------
    closure : HoleClosure
        The hole whose value is needed.
    """

    def __init__(self, closure: HoleClosure) -> None:
        super().__init__(f"hole ?{closure.hole.name} is needed in host code")
        self.closure = closure


_HOLE_PRESENCE: InstanceTable[QiecModel, bool] = InstanceTable()
"""Whether each module or term a run was given contains a typed hole."""


def _contains_holes(datum: QiecModel | None) -> bool:
    """Whether a module or term contains a typed hole, cached per object.

    Parameters
    ----------
    datum : QiecModel or None
        The module or term.

    Returns
    -------
    bool
        True when a hole occurs anywhere in it.
    """
    if datum is None:
        return False
    known = _HOLE_PRESENCE.get(datum)
    if known is None:
        known = bool(holes_in(datum))
        _HOLE_PRESENCE[datum] = known
    return known


class AttachmentBinding(QiecModel):
    """One host value attached to an otherwise serializable core term.

    The value and validator retain identity; its checked type compares
    by value.

    ``duplicable`` is a semantic assertion about the host value, not merely a
    promise that ``copy.copy`` happens to work.  Multi-shot resumptions reject
    captured attachment values unless this bit was supplied explicitly.

    Parameters
    ----------
    value
        The host value.
    type
        The type the value inhabits.
    validator
        The predicate that checks a host value against ``type``.
    duplicable
        Whether an unrestricted resumption may capture the value.
    """

    value: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    validator: RuntimeValidator = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    duplicable: bool = False


class RuntimeClause(QiecModel):
    """Executable operation clause and validator for the resumed value.

    Both executable callables retain identity.

    Parameters
    ----------
    invoke
        The clause body, called with the request, its resumption, and a
        clause context.
    result_validator
        The predicate every value resumed through this clause must pass.
    """

    invoke: OperationClause = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    result_validator: RuntimeValidator = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def _identity_return(value: object, _context: ClauseContext) -> object:
    """The default return clause: hand the value back unchanged.

    Parameters
    ----------
    value : object
        What the handled computation returned.
    _context : ClauseContext
        The clause context, unused by the identity.

    Returns
    -------
    object
        The value, unchanged. A handler that does not answer returns
        specially behaves as though it were not there for them.
    """
    return value


def _authored_clause(
    request: RuntimeRequest,
    _resume: Resumption,
    _context: ClauseContext,
) -> object:
    """Mark a clause whose body is a checked term rather than host code.

    The evaluator dispatches such a clause as machine frames and never
    invokes this function; reaching it means an authored handler was
    installed by something other than the evaluator's own dispatch.

    Parameters
    ----------
    request : RuntimeRequest
        The request that reached the clause.
    _resume : Resumption
        The continuation, unused.
    _context : ClauseContext
        The clause context, unused.

    Raises
    ------
    InvalidHandlerError
        Always.
    """
    raise InvalidHandlerError(
        f"authored clause for {request.operation} was invoked as host code"
    )


def _accept(_value: object) -> bool:
    """The default validator: accept anything.

    Parameters
    ----------
    _value : object
        The value to validate.

    Returns
    -------
    bool
        Always True. A clause that declares no runtime validator is
        checked statically and needs no further gate.
    """
    return True


class RuntimeHandler(QiecModel):
    """Executable attachment for a structural :class:`HandlerDef`.

    The checked definition contains coverage, grades, input/output types, and
    introduced effects.  This attachment contains only process-local code and
    state.  It is never serialized as QIEC.

    Definitions and clause maps compare by value. Executable callbacks
    retain identity, and each installation creates its own mutable state.

    Parameters
    ----------
    definition
        The checked declaration this attachment implements.
    clauses
        One runtime clause per covered operation, by identity.
    return_clause
        How the handler answers the computation's return; the identity
        return by default.
    input_validator
        The predicate the handled computation's result must pass.
    output_validator
        The predicate the handler's answer must pass.
    duplicable_context
        Whether an unrestricted resumption may capture an installation of
        this handler.
    mutable_context
        Whether an installation carries state; such a handler needs a
        ``context_factory`` so installations do not share it.
    fork_context
        Builds an independent copy of an installation for another shot;
        required when the context is both mutable and duplicable.
    context_factory
        Builds a fresh installation each time the handler is installed.
    on_enter
        Called when an installation is entered.
    on_exit
        Called once when the handled computation completes.
    on_drop
        Called once when the handled computation is abandoned instead;
        exclusive with ``on_exit``.
    """

    definition: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    clauses: Mapping[OperationId, RuntimeClause] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    return_clause: ReturnClause = dx.field(
        default=_identity_return, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    input_validator: RuntimeValidator = dx.field(
        default=_accept, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    output_validator: RuntimeValidator = dx.field(
        default=_accept, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    duplicable_context: bool = False
    mutable_context: bool = False
    fork_context: Callable[["RuntimeHandler"], "RuntimeHandler"] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    context_factory: Callable[[], "RuntimeHandler"] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    on_enter: Callable[[], None] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    on_exit: Callable[[], None] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    on_drop: Callable[[], None] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @dx.model_validator()
    def _validate_handler(self) -> None:
        """Check the executable clauses against the checked declaration.

        Raises
        ------
        InvalidHandlerError
            If the runtime implements an operation the declaration does
            not cover, or leaves a declared one unimplemented. Both
            directions matter: an extra clause would never be dispatched
            to, and a missing one would fail only when that operation was
            first performed, perhaps long after the handler was
            installed.
        """
        structural = {clause.operation for clause in self.definition.clauses}
        executable = set(self.clauses)
        unknown = executable - structural
        if unknown:
            rendered = ", ".join(str(operation) for operation in sorted(unknown))
            raise InvalidHandlerError(
                f"runtime handler {self.definition.name!r} implements undeclared "
                f"clauses: {rendered}"
            )
        missing = structural - executable
        if missing:
            rendered = ", ".join(str(operation) for operation in sorted(missing))
            raise InvalidHandlerError(
                f"runtime handler {self.definition.name!r} has no attachment for "
                f"declared clauses: {rendered}"
            )
        if self.fork_context is not None and not self.duplicable_context:
            raise InvalidHandlerError(
                "a handler with fork_context must declare a duplicable context"
            )
        if (
            self.mutable_context
            and self.duplicable_context
            and self.fork_context is None
        ):
            raise InvalidHandlerError("a mutable duplicable handler needs fork_context")


class _ParametricContexts(QiecModel):
    """A provider's context factory for a handler with a static telescope.

    Parameters
    ----------
    default
        Original context factory, for callers working at the declaration.
    specialize
        Build the provider's prototype at the instantiated declaration. Its
        own context factory then makes each fresh installation.
    """

    default: Callable[[], RuntimeHandler] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    specialize: Callable[[HandlerDef], RuntimeHandler] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def __call__(self) -> RuntimeHandler:
        """Make a fresh context at the original declaration.

        Returns
        -------
        RuntimeHandler
            The installation the provider would make without specialization.
        """
        return self.default()


class RuntimeAttachments(QiecModel):
    """Process-local values and handlers keyed by stable core identifiers.

    Each record owns fresh mutable tables whose identities survive updates.
    It also fixes what the invocation's numbers are and what samples and
    scores its distributions, so every provider attached to it and every
    clause running in it read the same.

    Parameters
    ----------
    values
        Attached host values by attachment identity.
    handlers
        Runtime handlers by handler identity.
    numbers
        The dtype and device of the invocation's numbers; torch's default
        floating dtype on the CPU unless given.
    distributions
        The backend that samples and scores the invocation's
        distributions; the installed backend unless given.
    """

    values: dict[AttachmentId, AttachmentBinding] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    handlers: dict[HandlerId, RuntimeHandler] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    numbers: NumberDomain = dx.field(default_factory=NumberDomain.default)
    distributions: DistributionBackend = dx.field(
        default_factory=distribution_backend, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def bind_value(
        self,
        attachment: AttachmentId,
        value: object,
        type: TypeExpr,
        *,
        validator: RuntimeValidator = _accept,
        duplicable: bool = False,
    ) -> AttachmentRef:
        """Attach a host value and return its stable core reference.

        Parameters
        ----------
        attachment : AttachmentId
            The identity the core term refers to the value by.
        value : object
            The host value.
        type : TypeExpr
            The type the core ascribes to it.
        validator : RuntimeValidator
            Checks the value really inhabits that type. The default
            accepts anything, for a value the static check already
            settles.
        duplicable : bool
            Whether the value may be copied. This is an assertion about
            the value, not a guess: a multi-shot resumption capturing a
            non-duplicable attachment is refused, because copying it
            would give two continuations a shared mutable thing.

        Returns
        -------
        AttachmentRef
            The core reference to use in a term.

        Raises
        ------
        InvalidHandlerError
            If the identity is already bound to a different value, type,
            validator, or duplicability. Rebinding is refused rather than
            overwriting, since a term already built would silently start
            meaning something else.
        RuntimeValidationError
            If the validator rejects the value.
        """
        _validate(value, validator, type, f"attachment {attachment}")
        binding = AttachmentBinding(
            value=value, type=type, validator=validator, duplicable=duplicable
        )
        previous = self.values.get(attachment)
        if previous is not None:
            same_binding = (
                previous.value is value
                and previous.type == type
                and previous.validator is validator
                and previous.duplicable == duplicable
            )
            if not same_binding:
                raise InvalidHandlerError(
                    f"runtime attachment {attachment} is already bound differently"
                )
        self.values[attachment] = binding
        return AttachmentRef(attachment=attachment, type=type)

    def bind_handler(self, handler: RuntimeHandler) -> HandlerId:
        """Attach executable clauses to their structural handler identity.

        Parameters
        ----------
        handler : RuntimeHandler
            The executable handler, already checked against its
            declaration.

        Returns
        -------
        HandlerId
            The identity it was bound under.

        Raises
        ------
        InvalidHandlerError
            If a different handler is already bound to that identity.
        """
        id = handler.definition.id
        previous = self.handlers.get(id)
        if previous is not None and previous is not handler:
            raise InvalidHandlerError(f"runtime handler {id} is already bound")
        self.handlers[id] = handler
        return id


class RuntimeRequest(QiecModel):
    """An evaluated request supplied to a process-local handler clause.

    The core request and address compare by value. Host arguments retain
    their tuple's identity and the live values it holds.

    Parameters
    ----------
    core
        The stable request as written, before evaluation.
    arguments
        The evaluated value arguments, in order.
    resumption_path
        The ordinal of each resumption taken to reach this request.
    dynamic_path
        The call, local-instance, and operation-clause frames live when
        the request was performed, outermost first within each path.
    iterations
        The traversals and loops whose bodies were running when the
        request was performed, outermost first: for each, which entry
        into a traversal or loop of the run it is and the index its body
        runs at.
    """

    core: EffectRequest = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[HeldValue, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    resumption_path: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    dynamic_path: tuple[DynamicAddressFrame, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    iterations: tuple[tuple[int, int], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def instance(self) -> EffectInstanceId:
        """The lexical instance this request was performed on.

        Returns
        -------
        EffectInstanceId
            The instance, which decides which handler answers.
        """
        return self.core.instance

    @property
    def operation(self) -> OperationId:
        """The operation requested.

        Returns
        -------
        OperationId
            The operation, which decides which clause answers.
        """
        return self.core.operation

    @property
    def address(
        self,
    ) -> tuple[
        str,
        tuple[tuple[str, str | int], ...],
        tuple[int, ...],
    ]:
        """Return the static, dynamic, and multi-shot address components.

        Returns
        -------
        tuple[str, tuple[tuple[str, str | int], ...], tuple[int, ...]]
            The source site, the dynamic address frames, and the
            resumption path. Active caller shots precede the shots already
            recorded in the request's rewritten provenance.
        """
        static, dynamic, declared_path = self.core.origin.dynamic_key()
        runtime = tuple((frame.scope, frame.key) for frame in self.dynamic_path)
        if self.core.origin.parents:
            # Generated requests can carry an already attributed dynamic path.
            prefix, clauses = dynamic, ()
        else:
            prefix = tuple(frame for frame in dynamic if frame[0] != _CLAUSE_SCOPE)
            clauses = tuple(frame for frame in dynamic if frame[0] == _CLAUSE_SCOPE)
        return (
            static,
            (*prefix, *runtime, *clauses),
            (*self.resumption_path, *declared_path),
        )


class ClauseComputation(QiecModel):
    """Ask the evaluator to run a structural clause body outside the handler.

    The computation compares by value; host bindings retain identity.

    Host values introduced by a handler must first be installed through
    :meth:`ClauseContext.attach`; arbitrary callback closures do not enter the
    computation tree.

    Parameters
    ----------
    computation
        The stable computation to run.
    bindings
        Locals the computation refers to, each with its evaluated value.
    """

    computation: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    bindings: tuple[tuple[Local, HeldValue], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class Forward(QiecModel):
    """Forward a request to an outer handler, optionally observing its reply.

    The optional response hook retains identity.

    Parameters
    ----------
    on_response
        Called with the outer handler's answer before it reaches the
        resumed computation, or ``None`` to forward blindly.
    """

    on_response: ResponseHook | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class TailResume(QiecModel):
    """Resume a clause's continuation in place, on the machine's own stack.

    The resumed host value retains identity, including tensor gradients.

    A foreign clause that answers with this resumes once, exactly as an
    authored ``resume(value)`` in tail position does: the captured frames
    return to the machine's stack and the handler's return clause applies
    when the computation completes. Unlike calling the resumption from
    the clause, which drives the continuation in a nested host call that
    stays pending until it returns, this leaves no host frame behind, so a
    multi-shot resumption captured later inside the same handler may run
    the continuation any number of times.

    Parameters
    ----------
    value
        What the resumed operation supplies.
    arguments
        The values the handler's parameters have while the continuation
        runs, or ``None`` to keep the installation's current ones.
    """

    value: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    arguments: tuple[HeldValue, ...] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class ContinuationFrame(QiecModel):
    """One frame of the reference evaluator's explicit continuation stack.

    The evaluator creates and consumes every frame. A handler clause sees
    frames only through the :class:`ClauseContext` and :class:`Resumption`
    the evaluator hands it, and never inspects or builds one itself; the
    class exists so those two constructors can name the stack they capture.

    Frame subclasses compare checked kernel terms by value and retain live
    environments, handler state, and callbacks by identity.
    """

    __slots__ = ()


class _BindFrame(ContinuationFrame):
    """A continuation frame awaiting the first half of a bind.

    Parameters
    ----------
    binder
        The local the awaited value is bound to.
    then
        The computation run once the value arrives.
    environment
        The bindings in scope for ``then``.
    """

    binder: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    then: Computation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class _TraverseFrame(ContinuationFrame):
    """A continuation frame collecting the runs of a traversal's body.

    Parameters
    ----------
    traversal
        The traversal.
    extent
        Its extent.
    results
        The results of the runs so far, in index order.
    environment
        The bindings in scope for the body, without the index.
    serial
        Which entry into a traversal or loop of the run this is, so two
        entries into one traversal are told apart.
    """

    traversal: Traverse = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    extent: int
    serial: int
    results: tuple[HeldValue, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class _LoopFrame(ContinuationFrame):
    """A continuation frame threading a loop's state through its body's runs.

    Parameters
    ----------
    loop
        The loop.
    extent
        Its extent.
    states
        The states after each completed run, in index order, when the
        loop collects them; otherwise empty.
    environment
        The bindings in scope for the body, without the state and index.
    serial
        Which entry into a traversal or loop of the run this is, so two
        entries into one loop are told apart.
    """

    loop: Loop = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    extent: int
    position: int
    serial: int
    states: tuple[HeldValue, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class _HandlerLifecycle(QiecModel):
    """One installation's finalization state, shared by every frame for it.

    Parameters
    ----------
    handler
        The installed handler.
    finalized
        A one-element list holding whether ``exit`` or ``drop`` has fired;
        a list so frozen frames can share and update it.
    """

    handler: RuntimeHandler = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    finalized: list[bool] = dx.field(
        default_factory=lambda: [False], opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def exit(self) -> None:
        """Finalize the handler because its computation completed.

        Idempotent, and exclusive with `drop`: a handler is finalized
        once, and which hook fires records whether its computation ran to
        completion or was abandoned. A handler holding a resource needs
        that distinction to know whether to commit or discard.
        """
        if self.finalized[0]:
            return
        self.finalized[0] = True
        if self.handler.on_exit is not None:
            self.handler.on_exit()

    def drop(self) -> None:
        """Finalize the handler because its computation was abandoned.

        Idempotent, and exclusive with `exit`. Abandonment happens when
        an enclosing clause does not resume, so the handled computation
        never reaches its end.
        """
        if self.finalized[0]:
            return
        self.finalized[0] = True
        if self.handler.on_drop is not None:
            self.handler.on_drop()


class _HandlerFrame(ContinuationFrame):
    """A stack frame marking an installed handler.

    Parameters
    ----------
    instance
        The effect instance the handler intercepts.
    lifecycle
        The installation's handler and finalization state.
    definition
        The checked declaration installed.
    environment
        The bindings in scope where the handler was installed.
    arguments
        The current values of the handler's parameters. A resumption that
        names new ones installs a frame carrying them, so a frame's own
        values never change.
    return_address
        The installation's address while its authored return clause runs.
    """

    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    lifecycle: _HandlerLifecycle = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    definition: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    arguments: tuple[HeldValue, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    return_address: DynamicAddressFrame | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )

    def bindings(self) -> Scope[Local, HeldValue]:
        """The environment an authored clause body of this frame starts from.

        Returns
        -------
        Scope[Local, HeldValue]
            The bindings at the installation, extended by the handler's
            parameters at their current values.
        """
        return Scope.of(self.environment).extend(
            zip(self.definition.parameters, self.arguments, strict=True)
        )

    def carrying(self, arguments: tuple[HeldValue, ...]) -> _HandlerFrame:
        """This installation with its parameters at other values.

        Parameters
        ----------
        arguments : tuple[HeldValue, ...]
            One value per parameter.

        Returns
        -------
        _HandlerFrame
            A frame sharing this one's lifecycle.
        """
        return _HandlerFrame(
            instance=self.instance,
            lifecycle=self.lifecycle,
            definition=self.definition,
            environment=self.environment,
            arguments=arguments,
            return_address=self.return_address,
        )

    @property
    def handler(self) -> RuntimeHandler:
        """The executable handler this frame installed.

        Returns
        -------
        RuntimeHandler
            The handler, reached through its lifecycle so the two cannot
            drift apart.
        """
        return self.lifecycle.handler


class _ResponseHookFrame(ContinuationFrame):
    """A stack frame observing the answer to a forwarded request.

    Parameters
    ----------
    hook
        Called with the answer as it passes back through this frame.
    """

    hook: ResponseHook = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class _DelimiterFrame(ContinuationFrame):
    """Stop a nested clause evaluation before consuming its outer context.

    Compared by identity: each host resumption or clause evaluation
    installs its own delimiter, and a value reaching one must return to
    exactly the host frame that installed it.
    """

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Compare delimiters by the host invocation that installed them.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            The delimiter's identity and no recursive child values.
        """
        return ((id(self),), ())


class _HostUnwind(BaseException):
    """A value reached a delimiter installed by an enclosing host resumption.

    A foreign clause resumes by re-entering the machine, and a request in
    the resumed continuation may be handled by a frame outside that
    clause's delimited region. When that outer clause in turn resumes and
    the value comes back to the inner delimiter, the inner host clause is
    the one that must receive it, and it is below on the host stack. The
    machine unwinds to it with this signal; the clauses passed over treat
    the resumed value as their answer, which is what a foreign clause is
    held to.

    Parameters
    ----------
    delimiter
        The delimiter reached.
    value
        The value that reached it.
    """

    def __init__(self, delimiter: _DelimiterFrame, value: object) -> None:
        super().__init__("value reached a delimiter of an enclosing host resumption")
        self.delimiter = delimiter
        self.value = value


class _CallActivation(QiecModel):
    """The address data allocated on entering a named computation.

    Parameters
    ----------
    callee
        The identity of the computation entered.
    name
        The callee's display name, for traces.
    serial
        The call's ordinal within the run, so two iterations of a
        recursive computation address their requests differently.
    call_history
        Source sites in this frame's tail-call chain. A repeated callee
        discards the history, so tail recursion uses bounded storage.
    """

    callee: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    serial: int
    call_history: tuple[tuple[ComputationId, SourceOrigin], ...] | None = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )

    @cached_property
    def address(self) -> DynamicAddressFrame:
        """The component this call contributes to a dynamic address.

        Returns
        -------
        DynamicAddressFrame
            The callee's name and the call's ordinal, under ``"call"``.
        """
        return DynamicAddressFrame(scope="call", key=f"{self.name}#{self.serial}")


class _CallFrame(ContinuationFrame):
    """A stack frame marking an entered named computation.

    Parameters
    ----------
    activation
        The call's address.
    environment
        The caller's bindings, restored when the call returns.
    """

    activation: _CallActivation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class _PureFrame(ContinuationFrame):
    """Restore lexical bindings without creating a call activation.

    Parameters
    ----------
    environment : Mapping
        The caller's lexical bindings.
    """

    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def _replaced_call_history(
    previous: _CallActivation, callee: ComputationId, origin: SourceOrigin
) -> tuple[tuple[ComputationId, SourceOrigin], ...] | None:
    """Extend a tail chain while its callee identities remain distinct.

    Parameters
    ----------
    previous : _CallActivation
        The replaced caller.
    callee : ComputationId
        The entered computation.
    origin : SourceOrigin
        The call site.

    Returns
    -------
    tuple[tuple[ComputationId, SourceOrigin], ...] or None
        The new history, or no history when a call recurs.
    """
    prior = previous.call_history
    if prior is None or any(entered == callee for entered, _ in prior):
        return None
    return (*prior, (callee, origin))


class _RestoredTraceAddresses(ContinuationFrame):
    """The live addresses around a residual computation.

    Parameters
    ----------
    addresses
        Saved calls and local instances in outer-to-inner order.
    previous
        The retired caller when the residual computation is a tail call.
    """

    addresses: tuple[_CallActivation | DynamicAddressFrame, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    previous: _CallActivation | None = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _InstanceFrame(ContinuationFrame):
    """A stack frame marking a live local effect instance.

    Parameters
    ----------
    instance
        The static identity of the allocated instance.
    serial
        The allocation's ordinal within the run, which distinguishes
        repeated allocations of one site reached through recursion.
    """

    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    serial: int

    @cached_property
    def address(self) -> DynamicAddressFrame:
        """The component this allocation contributes to a dynamic address.

        Returns
        -------
        DynamicAddressFrame
            The allocation's ordinal, under ``"instance"``.
        """
        return DynamicAddressFrame(scope="instance", key=self.serial)


class _MaskFrame(ContinuationFrame):
    """A stack frame routing one instance's requests past a handler.

    Parameters
    ----------
    instance
        The masked instance. A request to it searching outward through
        this frame skips the next handler of the instance it meets.
    """

    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _ClauseFrame(ContinuationFrame):
    """A stack frame beneath an authored clause body while it runs.

    The frame stands where the handler stood: the clause body's answer
    flows through it into the handler's outer continuation, and a
    ``resume`` inside the body finds its continuation here.

    Parameters
    ----------
    resumption
        The continuation captured for the clause.
    definition
        The instantiated handler declaration.
    handler
        The handler's runtime validators.
    environment
        The bindings in scope at the handler, restored after the answer.
    resumption_path
        The address the handler's continuation runs under, restored after
        the answer.
    clause_path
        The clause ancestry of the triggering request, extended for this
        invocation when it is linear.
    """

    resumption: Resumption = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    definition: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: RuntimeHandler = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    resumption_path: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    clause_path: tuple[DynamicAddressFrame, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


class _AnswerFrame(ContinuationFrame):
    """A stack frame beneath an authored return clause body while it runs.

    Parameters
    ----------
    handler
        The handler frame whose return clause is running.
    """

    handler: _HandlerFrame = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class _PathFrame(ContinuationFrame):
    """A stack frame restoring the resumption address after a shot.

    Parameters
    ----------
    resumption_path
        The address in force before the shot began.
    clause_path
        The clause ancestry outside the captured continuation, when this
        shot suspends an authored clause. Reinstated frames can restore
        their own ancestry within that capture.
    """

    resumption_path: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    clause_path: tuple[DynamicAddressFrame, ...] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )


class _Returned(QiecModel):
    """A value flowing back into the stack, as the machine's other state.

    Parameters
    ----------
    value
        The host value being returned.
    """

    value: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class _Continue(QiecModel):
    """An instruction from dispatch to keep driving in the caller's loop.

    Parameters
    ----------
    current
        The computation, or returned value, to continue with.
    environment
        The bindings to continue under.
    resumption_path
        The address to continue under.
    """

    current: Computation | _Returned = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    resumption_path: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type _Frame = (
    _BindFrame
    | _HandlerFrame
    | _ResponseHookFrame
    | _DelimiterFrame
    | _CallFrame
    | _PureFrame
    | _RestoredTraceAddresses
    | _InstanceFrame
    | _MaskFrame
    | _ClauseFrame
    | _AnswerFrame
    | _PathFrame
    | _TraverseFrame
    | _LoopFrame
)

_FRAME_CLASSES = (
    _BindFrame,
    _HandlerFrame,
    _ResponseHookFrame,
    _DelimiterFrame,
    _CallFrame,
    _PureFrame,
    _RestoredTraceAddresses,
    _InstanceFrame,
    _MaskFrame,
    _ClauseFrame,
    _AnswerFrame,
    _PathFrame,
    _TraverseFrame,
    _LoopFrame,
)

_FRAME_TYPES = frozenset(_FRAME_CLASSES)


def _frames(stack: tuple[ContinuationFrame, ...]) -> tuple[_Frame, ...]:
    """Narrow a captured stack to the evaluator's closed set of frames.

    Parameters
    ----------
    stack : tuple[ContinuationFrame, ...]
        The frames, outermost first.

    Returns
    -------
    tuple[_Frame, ...]
        The same frames, typed as the closed union the machine matches on.

    Raises
    ------
    TypeError
        If a frame is not one the evaluator creates.
    """
    if _FRAME_TYPES.issuperset(map(type, stack)):
        return cast("tuple[_Frame, ...]", stack)
    narrowed: list[_Frame] = []
    for frame in stack:
        if not isinstance(frame, _FRAME_CLASSES):
            raise TypeError(f"not an evaluator continuation frame: {frame!r}")
        narrowed.append(frame)
    return tuple(narrowed)


class ClauseContext:
    """Disciplined runtime services available to an attached handler clause.

    Parameters
    ----------
    evaluator
        The evaluator running the clause.
    environment
        The bindings in scope at the handler.
    outer_stack
        The continuation frames outside the handler.
    resumption_path
        The ordinal of each resumption taken to reach the clause.
    request
        The request the clause answers, or ``None`` in a return clause.
    arguments
        The current values of the handler's parameters.
    """

    __slots__ = (
        "_arguments",
        "_environment",
        "_evaluator",
        "_outer_stack",
        "_request",
        "_resumption_path",
    )

    def __init__(
        self,
        evaluator: Evaluator,
        environment: Mapping[Local, object],
        outer_stack: tuple[ContinuationFrame, ...],
        resumption_path: tuple[int, ...],
        request: RuntimeRequest | None,
        arguments: tuple[object, ...],
    ) -> None:
        self._evaluator = evaluator
        self._arguments = arguments
        self._environment = environment
        self._outer_stack = _frames(outer_stack)
        self._resumption_path = resumption_path
        self._request = request

    @property
    def request(self) -> RuntimeRequest | None:
        """The request this clause is answering.

        Returns
        -------
        RuntimeRequest or None
            The request, or None in a return clause, which answers a
            completed computation rather than an operation.
        """
        return self._request

    @property
    def arguments(self) -> tuple[object, ...]:
        """The current values of the handler's parameters.

        Returns
        -------
        tuple[object, ...]
            One value per declared parameter, in declaration order.
        """
        return self._arguments

    @property
    def attachments(self) -> RuntimeAttachments:
        """The host values available to this clause.

        Returns
        -------
        RuntimeAttachments
            The evaluator's attachment table.
        """
        return self._evaluator.attachments

    def _enclosing_computation(self) -> ComputationId | None:
        """Recover the nearest active ordinary call's nominal identity.

        Returns
        -------
        ComputationId or None
            The checked call before this handler installation, if it exists.
        """
        for frame in reversed(self._outer_stack):
            if isinstance(frame, _CallFrame):
                return frame.activation.callee
        return None

    def emit_trace(
        self,
        event: str,
        detail: Callable[[], Mapping[str, object] | None],
    ) -> None:
        """Emit a handler event through an installed execution observer.

        Parameters
        ----------
        event
            The stable event name.
        detail
            A function producing JSON-compatible data, or None to omit
            the event. Without a trace hook, the function is never called.
        """
        hook = self._evaluator.trace_hook
        if hook is not None and (payload := detail()) is not None:
            hook(event, payload)

    def spend_step(self) -> None:
        """Charge native clause work to the enclosing run's fuel."""
        self._evaluator._tick()

    def evaluate(self, computation: Computation) -> object:
        """Evaluate a clause body in the outer handler context.

        A delimiter prevents the clause body from consuming the continuation
        outside the handled expression.  Effects performed here can reach only
        handlers outside the matched handler, which is the chosen deep-handler
        semantics.

        Parameters
        ----------
        computation : Computation
            The clause body to run.

        Returns
        -------
        object
            What the body produced.
        """
        delimiter = _DelimiterFrame()
        stack = [*self._outer_stack, delimiter]
        return self._evaluator._evaluate_delimited(
            computation,
            Scope.of(self._environment),
            stack,
            self._outer_stack,
            self._resumption_path,
            delimiter,
        )

    def call(
        self, computation: ComputationId, arguments: tuple[HeldValue, ...]
    ) -> object:
        """Run a computation of the running module on values, in the outer context.

        A foreign handler that needs what a module computes, such as the
        normal form of a term, runs the module's computation here, as a
        call would: its parameters are bound to the values, and a
        delimiter keeps the run inside the handler, as in `evaluate`.

        Parameters
        ----------
        computation : ComputationId
            A computation of the running module with no static
            parameters.
        arguments : tuple[HeldValue, ...]
            One value per parameter.

        Returns
        -------
        object
            What the computation produced.

        Raises
        ------
        UnknownComputationError
            If the running module has no such computation.
        EvaluationError
            If it takes static arguments or another number of values.
        """
        callee = self._evaluator._computations.get(computation)
        if callee is None:
            raise UnknownComputationError(
                f"a handler calls computation {computation}, which this "
                "evaluator has no body for"
            )
        if callee.telescope:
            raise EvaluationError(
                f"a handler calls {callee.name!r}, which takes static arguments"
            )
        if len(arguments) != len(callee.parameters):
            raise EvaluationError(
                f"a handler supplies {len(arguments)} arguments to "
                f"{callee.name!r}, which takes {len(callee.parameters)}"
            )
        delimiter = _DelimiterFrame()
        stack = [*self._outer_stack, delimiter]
        return self._evaluator._evaluate_delimited(
            callee.body,
            Scope(zip(callee.parameters, arguments, strict=True)),
            stack,
            self._outer_stack,
            self._resumption_path,
            delimiter,
        )

    def attach(
        self,
        value: object,
        type: TypeExpr,
        *,
        role: str,
        validator: RuntimeValidator = _accept,
        duplicable: bool = False,
    ) -> AttachmentRef:
        """Install a generated host value under a deterministic runtime ID.

        Parameters
        ----------
        value : object
            The host value to attach.
        type : TypeExpr
            The type the core ascribes to it.
        role : str
            What the value is for, which enters its derived identity.
        validator : RuntimeValidator
            Checks the value inhabits the type.
        duplicable : bool
            Whether the value may be copied by a multi-shot resumption.

        Returns
        -------
        AttachmentRef
            A reference usable in a core term. The identity derives from
            the run, the request, and the role rather than being
            generated, so a trace can name the same attachment twice.
        """
        if self._request is None:
            seed: tuple[object, ...] = (
                self._evaluator._run_serial,
                "return-clause",
                self._resumption_path,
                role,
            )
        else:
            seed = (
                self._evaluator._run_serial,
                self._request.address,
                str(self._request.operation),
                role,
            )
        id = AttachmentId.derive("runtime-generated", *seed)
        return self.attachments.bind_value(
            id,
            value,
            type,
            validator=validator,
            duplicable=duplicable,
        )


_COMPETING_CLAUSE_OWNERS = object()


class Resumption:
    """Dynamically checked, delimited continuation supplied to one clause.

    Parameters
    ----------
    evaluator
        The evaluator that captured the continuation.
    request
        The request whose result the continuation awaits.
    grade
        How often the clause may invoke the continuation.
    captured_environment
        The bindings in scope at the request.
    captured_stack
        The continuation frames between the request and the handler.
    outer_stack
        The continuation frames outside the handler.
    validator
        The predicate every resumed value must pass.
    path
        The ordinal of each resumption taken to reach the clause.
    """

    __slots__ = (
        "_captured_environment",
        "_captured_stack",
        "_calls",
        "_closed",
        "_evaluator",
        "_grade",
        "_omega_owner",
        "_outer_stack",
        "_path",
        "_request",
        "_seed_stack",
        "_owned_start",
        "_sharing_owner",
        "_validator",
    )

    def __init__(
        self,
        evaluator: Evaluator,
        request: RuntimeRequest,
        grade: ResumptionGrade | ResumptionInterval,
        captured_environment: Mapping[Local, object],
        captured_stack: tuple[ContinuationFrame, ...],
        outer_stack: tuple[ContinuationFrame, ...],
        validator: RuntimeValidator,
        path: tuple[int, ...],
    ) -> None:
        self._evaluator = evaluator
        self._request = request
        self._grade = grade
        self._captured_environment = captured_environment
        self._captured_stack = _frames(captured_stack)
        self._outer_stack = _frames(outer_stack)
        self._validator = validator
        self._path = path
        self._calls = 0
        self._closed = False
        self._omega_owner = (
            object()
            if (
                grade is ResumptionGrade.UNRESTRICTED
                or isinstance(grade, ResumptionInterval)
            )
            else None
        )
        self._sharing_owner: object | None = None
        delimiters = tuple(
            index
            for index, frame in enumerate(self._captured_stack)
            if isinstance(frame, _DelimiterFrame)
        )
        self._owned_start = delimiters[-1] + 1 if delimiters else 0
        if isinstance(grade, ResumptionInterval) and (
            len(self._captured_stack) != 2
            or not isinstance(self._captured_stack[0], _HandlerFrame)
            or not isinstance(self._captured_stack[1], _BindFrame)
        ):
            raise ResumptionUsageError(
                "resumption interval requires an isolated owned capture"
            )
        if self._omega_owner is not None:
            evaluator._validate_duplicable_capture(
                captured_environment,
                self._captured_stack[self._owned_start :],
            )
            # Snapshot before the clause body runs. Every shot, including the
            # first, forks from this untouched seed rather than a previous
            # branch or the live handler context.
            self._seed_stack = self._fork_owned(self._captured_stack)
        else:
            self._seed_stack = self._captured_stack

    @property
    def grade(self) -> ResumptionGrade | ResumptionInterval:
        """The grade this resumption is held to.

        Returns
        -------
        ResumptionGrade or ResumptionInterval
            The declared grade, checked statically and again here.
        """
        return self._grade

    @property
    def calls(self) -> int:
        """How many times this resumption has been invoked so far.

        Returns
        -------
        int
            The count, which the grade bounds.
        """
        return self._calls

    def __call__(
        self, value: object, arguments: tuple[HeldValue, ...] | None = None
    ) -> object:
        """Resume the suspended computation with a value.

        The static analysis already rejects a clause that can exceed its
        grade. This guard stays because it protects against a foreign
        handler, whose body the analysis never saw, and against a
        compiler bug: a grade is what lets a runtime discard a
        continuation, so exceeding it is not recoverable.

        Parameters
        ----------
        value : object
            What the resumed operation supplies.
        arguments : tuple[HeldValue, ...] or None
            The values the handler's parameters have while the
            continuation runs, or ``None`` to keep the current ones.

        Returns
        -------
        object
            What the resumed computation produced.

        Raises
        ------
        ResumptionUsageError
            If the next call exceeds the grade's upper bound or an
            interval token is closed or shared.
        NonDuplicableContinuationError
            If an unrestricted resumption would have to copy a captured
            value that is not duplicable.
        RuntimeValidationError
            If the value does not inhabit the operation's result type.
        """
        captured, path = self._begin_shot(value, arguments)
        # Outer handlers remain visible to effects performed by the resumed
        # continuation, but the delimiter prevents normal completion from
        # consuming the continuation outside the handled expression.
        delimiter = _DelimiterFrame()
        stack = [*self._outer_stack, delimiter, *captured]
        protected = (
            *self._outer_stack,
            *captured[: self._owned_start],
        )
        try:
            return self._evaluator._drive_value(
                value,
                Scope.of(self._captured_environment),
                stack,
                path,
                delimiter,
            )
        except _HostUnwind as unwind:
            if unwind.delimiter is not delimiter:
                raise
            return unwind.value
        except _HoleNeeded as needed:
            raise _HoleNeededInHost(needed.closure) from None
        finally:
            # A normally returned shot has already exited every copied frame.
            # Exceptional or delimited exits leave some frames live.  Lifecycle
            # guards make this final sweep exact-once in either case.
            self._evaluator._drop_local_handlers(
                (*captured[self._owned_start :], *stack),
                protected,
            )

    def _begin_shot(
        self, value: object, arguments: tuple[HeldValue, ...] | None
    ) -> tuple[list[_Frame], tuple[int, ...]]:
        """Check the grade and value, then produce the frames for one shot.

        Parameters
        ----------
        value : object
            What the resumed operation supplies.
        arguments : tuple[HeldValue, ...] or None
            The values the handler's parameters have while the shot runs,
            or ``None`` to keep the ones captured with it. They are held by
            the shot's own handler frame, so two shots never share them.

        Returns
        -------
        tuple[list[_Frame], tuple[int, ...]]
            The captured frames to drive the value through, forked from
            the pristine snapshot for an unrestricted resumption and the
            live capture otherwise, and the resumption address the shot
            runs under.

        Raises
        ------
        ResumptionUsageError
            If the next call exceeds the grade's upper bound or an
            interval token is closed or shared.
        NonDuplicableContinuationError
            If an unrestricted resumption would have to copy a captured
            value that is not duplicable.
        RuntimeTypeMismatch
            If the value does not inhabit the operation's result type, or a
            parameter value its parameter's type.
        InvalidHandlerError
            If the parameter values given do not match the parameters in
            number.
        """
        next_call = self._calls + 1
        if isinstance(self._grade, ResumptionInterval):
            if self._closed or self._sharing_owner is not None:
                raise ResumptionUsageError(
                    "resumption interval token is closed or shared"
                )
            if next_call > self._grade.maximum:
                raise ResumptionUsageError(
                    f"resumption interval {self._grade.value} exceeds its upper bound"
                )
        if self._grade is ResumptionGrade.ZERO:
            raise ResumptionUsageError("a grade-0 clause cannot resume")
        if (
            self._grade in (ResumptionGrade.AFFINE, ResumptionGrade.LINEAR)
            and next_call > 1
        ):
            raise ResumptionUsageError(
                f"a {self._grade.value!r} resumption was invoked more than once"
            )
        _validate(
            value,
            self._validator,
            self._request.core.result_type,
            f"result of operation {self._request.operation}",
        )
        self._calls = next_call
        if self._evaluator.trace_hook is not None:
            self._evaluator._emit_trace(
                "resumption.invoked",
                {
                    "operation": str(self._request.operation),
                    "instance": str(self._request.instance),
                    "grade": self._grade.value,
                    "shot": next_call - 1,
                },
            )
        captured = (
            list(self._fork_owned(self._seed_stack))
            if self._omega_owner is not None
            else list(self._captured_stack)
        )
        if arguments is not None:
            handler = captured[0]
            assert isinstance(handler, _HandlerFrame)
            self._evaluator._validate_parameters(handler.definition, arguments)
            captured[0] = handler.carrying(arguments)
        shot_path = self._path
        if self._omega_owner is not None:
            shot_path = (*shot_path, next_call - 1)
        return captured, shot_path

    def _check_completed(self) -> None:
        """Check lower usage when the clause completes.

        Raises
        ------
        ResumptionUsageError
            If a linear clause finished without resuming exactly once,
            or the token fails its interval or exclusive retirement check.
        """
        if isinstance(self._grade, ResumptionInterval):
            if self._closed or self._sharing_owner is not None:
                raise ResumptionUsageError("resumption interval token must retire once")
            if self._calls < self._grade.minimum:
                raise ResumptionUsageError(
                    f"resumption interval {self._grade.value} misses its lower bound"
                )
        if self._grade is ResumptionGrade.LINEAR and self._calls != 1:
            raise ResumptionUsageError(
                "a grade-'1' resumption must be invoked exactly once"
            )

    def _take_abandoned_capture(
        self, owner: object | None = None
    ) -> tuple[_Frame, ...]:
        """Take the owned suffix of an unspent, terminal clause token.

        Parameters
        ----------
        owner : object or None
            The single completed multi-shot owner whose aliases have all
            retired, or ``None`` to require that the token was never shared.

        Returns
        -------
        tuple of _Frame
            The frames to release once, excluding any borrowed delimiter
            prefix, or an empty tuple when ownership remains unresolved.
        """
        if (
            self._closed
            or self._calls
            or self._sharing_owner is not owner
            or self._omega_owner is not None
        ):
            return ()
        self._closed = True
        return self._captured_stack[self._owned_start :]

    def _close_handled_capture(
        self, *, abandon_owned_clauses: bool = False, retire_omega_capture: bool = False
    ) -> None:
        """Finalize continuations consumed by this handler clause.

        Idempotent. Every owned frame is dropped even if an earlier drop
        raised, and the first failure is re-raised afterwards, so one
        handler's failing finalizer cannot leave the rest of the captured
        stack un-finalized.

        Parameters
        ----------
        abandon_owned_clauses : bool
            Whether a completed authored grade-zero clause abandons its
            suspended, unshared capture.
        retire_omega_capture : bool
            Whether an authored multi-shot clause has returned a validated
            answer after all its own shots finished.

        Raises
        ------
        BaseException
            The first failure raised by any finalizer, after the rest
            have run.
        """
        if self._closed:
            return
        self._closed = True
        terminal_owner = None
        if (
            retire_omega_capture
            and self._sharing_owner is None
            and self._owned_start == 0
            and not any(
                isinstance(frame, _DelimiterFrame) for frame in self._outer_stack
            )
        ):
            terminal_owner = self._omega_owner
        pending: list[BaseException] = []
        try:
            self._evaluator._drop_stack(
                self._captured_stack[self._owned_start :],
                abandon_owned_clauses=(
                    abandon_owned_clauses and self._sharing_owner is None
                ),
                terminal_owner=terminal_owner,
            )
        except BaseException as error:
            pending.append(error)
        if self._omega_owner is not None:
            try:
                self._evaluator._drop_stack(self._seed_stack[self._owned_start :])
            except BaseException as error:
                pending.append(error)
        if pending:
            raise pending[0]

    def _release_forward_seed(self) -> None:
        """Discard only an unrestricted snapshot when forwarding the live stack."""
        if self._omega_owner is not None:
            self._evaluator._drop_stack(self._seed_stack[self._owned_start :])

    def _fork_owned(self, stack: tuple[_Frame, ...]) -> tuple[_Frame, ...]:
        """Copy the frames this clause owns, sharing the rest.

        A multi-shot resumption needs its own copy of what it captured,
        or two shots would share one handler's state. Frames below the
        owned region belong to an enclosing context and are shared rather
        than copied, since the clause does not control their lifetime.

        Parameters
        ----------
        stack : tuple[_Frame, ...]
            The stack to fork.

        Returns
        -------
        tuple[_Frame, ...]
            The shared prefix followed by forked copies of the owned
            frames.
        """
        prefix = stack[: self._owned_start]
        owned = stack[self._owned_start :]
        assert self._omega_owner is not None
        return (*prefix, *self._evaluator._fork_stack(owned, owner=self._omega_owner))


def _validate(
    value: object,
    validator: RuntimeValidator,
    expected: TypeExpr,
    subject: str,
) -> None:
    """Check a host value against the type the core ascribes to it.

    Parameters
    ----------
    value : object
        The host value.
    validator : RuntimeValidator
        The predicate to apply.
    expected : TypeExpr
        The type the core believes the value has, named in any
        diagnostic.
    subject : str
        What is being validated.

    Raises
    ------
    RuntimeTypeMismatch
        If the validator returns False, or raises. A raising validator is
        reported as a mismatch rather than propagating, so a caller need
        handle only one failure class at the boundary.
    """
    try:
        accepted = validator(value)
    except Exception as error:
        raise RuntimeTypeMismatch(
            f"validator raised for {subject} at type {expected!r}: {error}"
        ) from error
    if accepted is False:
        raise RuntimeTypeMismatch(
            f"{subject} does not inhabit the checked type {expected!r}: {value!r}"
        )


def trip_count(value: object) -> int:
    """The trip count a loop computes when it runs.

    Parameters
    ----------
    value : object
        The machine value of the loop's count.

    Returns
    -------
    int
        The count.

    Raises
    ------
    EvaluationError
        If the value is not a nonnegative integer.
    """
    if (
        isinstance(value, torch.Tensor)
        and value.dim() == 0
        and not (
            value.is_floating_point() or value.is_complex() or value.dtype == torch.bool
        )
    ):
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EvaluationError(f"a loop's count is a nonnegative integer, not {value!r}")
    return value


def _literal_size(size: IndexTerm, family: str) -> IndexLiteral:
    """A static argument of a declared family, at evaluation time.

    Parameters
    ----------
    size : IndexTerm
        The argument.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    IndexLiteral
        The argument, a literal.

    Raises
    ------
    EvaluationError
        If the argument is not a literal once every binder is instantiated.
    """
    if isinstance(size, IndexLiteral):
        return size
    raise EvaluationError(
        f"a static argument of distribution {family!r} has no literal size"
    )


def _extent(axis: PlateAxis) -> int:
    """The literal extent of a plate axis.

    Parameters
    ----------
    axis : PlateAxis
        The axis.

    Returns
    -------
    int
        Its size.

    Raises
    ------
    EvaluationError
        If the size is not a literal natural number at evaluation time.
    """
    if isinstance(axis.size, IndexLiteral) and isinstance(axis.size.value, int):
        return axis.size.value
    raise EvaluationError(f"plate axis {axis.name!r} has no literal extent")


def _tensor_operand(value: object, what: str) -> torch.Tensor:
    """Require a machine value to be a tensor of numbers.

    Parameters
    ----------
    value : object
        The value.
    what : str
        What takes it, for the diagnostic.

    Returns
    -------
    torch.Tensor
        The value.

    Raises
    ------
    EvaluationError
        If the value is not a tensor.
    """
    if not isinstance(value, torch.Tensor):
        raise EvaluationError(f"{what} takes a tensor of numbers")
    return value


def _require_indices(index: torch.Tensor, extent: int, what: str) -> None:
    """Require every entry of an index tensor to select one of ``extent`` slices.

    Parameters
    ----------
    index : torch.Tensor
        Integer indices.
    extent : int
        The number of slices.
    what : str
        What indexes, for the diagnostic.

    Raises
    ------
    EvaluationError
        If the index is not of integers or an entry is outside the range.
    """
    if index.dtype.is_floating_point or index.dtype == torch.bool:
        raise EvaluationError(f"{what} index is not an Int")
    demand(
        (index >= 0) & (index < extent),
        lambda: EvaluationError(f"{what} index is outside {extent} slices"),
    )


def _gather(source: object, index: object) -> object:
    """Select along a tensor's outermost axis.

    Parameters
    ----------
    source : object
        A tensor of numbers, or nested tuples of structured values.
    index : object
        An Int, or a tensor of them.

    Returns
    -------
    object
        The selected slices, shaped like the index followed by the
        source's inner axes; for structured values, nested tuples of
        slices shaped like the index.

    Raises
    ------
    EvaluationError
        If the source is not a tensor or an index is out of range.
    """
    selector = _tensor_operand(index, "gather")
    if isinstance(source, torch.Tensor):
        if source.dim() == 0:
            raise EvaluationError("gather selects from a scalar")
        slices = int(source.shape[0])
        _require_indices(selector, slices, "gather")
        if depends_on_position(selector):
            # A position the check refuses reads a slice that exists.
            selector = selector.clamp(0, slices - 1)
        return source[selector]
    if not isinstance(source, tuple):
        raise EvaluationError("gather selects from a non-tensor runtime value")
    if selector.dim() > 0:
        return tuple(_gather(source, entry) for entry in selector.unbind(0))
    if source and depends_on_position(selector):
        return _gathered_entries(source, selector)
    position = host_index(selector, "gather index")
    if not 0 <= position < len(source):
        raise EvaluationError(
            f"gather index {position!r} is outside {len(source)} slices"
        )
    return source[position]


def _gathered_entries(source: tuple[object, ...], selector: torch.Tensor) -> object:
    """Select one of a tuple of entries by an index that varies with the position.

    The entries are held field by field, each field's tensors stacked
    along a new axis, and the index selects along it.

    Parameters
    ----------
    source : tuple[object, ...]
        The entries, at least one.
    selector : torch.Tensor
        The index, a scalar at each position.

    Returns
    -------
    object
        The entry at each position.

    Raises
    ------
    PositionDependentControl
        If the entries are not tensors of one structure, so the index
        selects among host values.
    EvaluationError
        If the index is outside their range.
    """
    found = [_packable_entry(entry) for entry in source]
    packed = [entry for entry in found if entry is not None]
    if (
        not packed
        or len(packed) < len(found)
        or any(own != packed[0][1] for _, own in packed)
    ):
        # Entries with no tensor form, or of different structure (laws of
        # different families, say), have no field-wise form: the choice
        # among them is a host value.
        raise PositionDependentControl("a gather index")
    layout = packed[0][1]
    _require_indices(selector, len(source), "gather")
    position = selector.clamp(0, len(source) - 1)
    columns = zip(*(leaves for leaves, _ in packed), strict=True)
    return _entry_of(layout, iter(torch.stack(column)[position] for column in columns))


def _transformed(value: torch.Tensor, transform: str) -> torch.Tensor:
    """Apply the transform of an affine or table head.

    Parameters
    ----------
    value : torch.Tensor
        The head's raw coordinates.
    transform : str
        ``"identity"``, ``"exp"``, or ``"exp_floor"``.

    Returns
    -------
    torch.Tensor
        The coordinates; ``exp_floor`` keeps every scale at least
        `SCALE_FLOOR`.
    """
    if transform == "exp":
        return torch.exp(value)
    if transform == "exp_floor":
        return torch.clamp(torch.exp(value), min=SCALE_FLOOR)
    return value


def _affine(
    head: AffineMap,
    evaluate: Callable[[Value, Mapping[Local, object]], object],
    environment: Mapping[Local, object],
) -> torch.Tensor:
    """Apply one head of an affine map to its sources.

    Parameters
    ----------
    head : AffineMap
        The head.
    evaluate : Callable[[Value, Mapping[Local, object]], object]
        Evaluates a value term.
    environment : Mapping[Local, object]
        The runtime environment.

    Returns
    -------
    torch.Tensor
        The head's coordinates, a scalar for a one-row head.

    Raises
    ------
    EvaluationError
        If the weight, bias, or a source is not shaped as typed.
    """
    weight = _tensor_operand(evaluate(head.weight, environment), "an affine map")
    bias = _tensor_operand(evaluate(head.bias, environment), "an affine map")
    sources = [
        _tensor_operand(evaluate(source, environment), "an affine map").reshape(-1)
        for source in head.sources
    ]
    row = torch.cat(sources) if sources else weight.new_zeros(0)
    if weight.dim() != 2 or bias.dim() != 1:
        raise EvaluationError("an affine map's weight and bias are tensors")
    rows = slice(head.row_offset, head.row_offset + head.rows)
    if int(weight.shape[1]) != int(row.shape[0]) or head.row_offset + head.rows > int(
        weight.shape[0]
    ):
        raise EvaluationError("an affine map's weight row does not fit its sources")
    coordinates = _transformed(
        torch.mv(weight[rows], row.to(weight.dtype)) + bias[rows], head.transform
    )
    return coordinates[0] if head.rows == 1 else coordinates


def _table(
    head: TableMap,
    evaluate: Callable[[Value, Mapping[Local, object]], object],
    environment: Mapping[Local, object],
) -> torch.Tensor:
    """Read one head of a table-indexed map at its index.

    Parameters
    ----------
    head : TableMap
        The head.
    evaluate : Callable[[Value, Mapping[Local, object]], object]
        Evaluates a value term.
    environment : Mapping[Local, object]
        The runtime environment.

    Returns
    -------
    torch.Tensor
        The head's coordinates, a scalar for a one-column head.

    Raises
    ------
    EvaluationError
        If the table is not a matrix, the index not an Int within it, or
        the block not within a row.
    """
    table = _tensor_operand(evaluate(head.table, environment), "a table map")
    index = _tensor_operand(evaluate(head.index, environment), "a table map")
    if table.dim() != 2 or index.dim() != 0:
        raise EvaluationError("a table map reads a matrix at an Int index")
    if head.row_offset + head.rows > int(table.shape[1]):
        raise EvaluationError("a table map's block does not fit its table row")
    _require_indices(index, int(table.shape[0]), "a table map's")
    block = table[index][head.row_offset : head.row_offset + head.rows]
    coordinates = _transformed(block, head.transform)
    return coordinates[0] if head.rows == 1 else coordinates


def _reduce(
    operator: str,
    value: torch.Tensor,
    domain: NumberDomain,
    *,
    dim: int | None = None,
) -> torch.Tensor:
    """Summarize a tensor or interpret a structured score matrix.

    Parameters
    ----------
    operator : str
        The reduction.
    value : torch.Tensor
        The tensor.
    domain : NumberDomain
        The run's numbers, which hold the mean of integers.
    dim : int or None, optional
        The axis to reduce. By default a scalar reduction flattens the
        tensor first.

    Returns
    -------
    torch.Tensor
        The reduction. An empty sum is zero, an empty product one, and an
        empty log-sum-exp negative infinity, each with zero gradient. A
        maximum or minimum selects the first of tied entries, which
        receives the whole gradient.

    Raises
    ------
    EvaluationError
        If mean, minimum, or maximum is requested for an empty tensor,
        or the score matrix for a projective partition is outside its domain.
    """
    if operator == "projective_tree_partition":
        try:
            return projective_tree_partition(value)
        except ValueError as error:
            raise EvaluationError(str(error)) from error
    if dim is None:
        if value.ndim != 1:
            value = value.reshape(-1)
        dim = 0
    if operator == "sum":
        return value.sum(dim)
    if operator == "prod":
        return value.prod(dim)
    if operator == "logsumexp":
        return LOG_PROB.join(value, dim)
    if int(value.shape[dim]) == 0:
        raise EvaluationError(f"{operator} of an empty tensor")
    if operator == "mean":
        real = (
            value
            if value.is_floating_point() or value.is_complex()
            else domain.real_of(value)
        )
        return real.mean(dim)
    if operator == "max":
        return value.max(dim).values
    if operator == "min":
        return value.min(dim).values
    raise EvaluationError(f"unknown reduction {operator!r}")


def _rowwise(operator: str, value: torch.Tensor) -> torch.Tensor:
    """Apply an operation along a tensor's last axis.

    Parameters
    ----------
    operator : str
        The operation.
    value : torch.Tensor
        The tensor.

    Returns
    -------
    torch.Tensor
        A tensor of the same shape.

    Raises
    ------
    EvaluationError
        If the value has no axis.
    """
    if value.dim() == 0:
        raise EvaluationError(f"{operator} takes a tensor")
    if operator == "softmax":
        return torch.softmax(value, dim=-1)
    if operator == "log_softmax":
        return torch.log_softmax(value, dim=-1)
    if operator == "cumsum":
        return torch.cumsum(value, dim=-1)
    if operator == "sort":
        return torch.sort(value, dim=-1).values
    return value / value.sum(dim=-1, keepdim=True)


@lru_cache(maxsize=128)
def _kernel_free_locals(
    function: Lambda, group: tuple[RecursiveBinding, ...]
) -> frozenset[Local]:
    """Read the captures of a function and the recursive group it can call.

    Parameters
    ----------
    function : Lambda
        The callback's checked lambda.
    group : tuple of RecursiveBinding
        The recursive bindings available in the callback's environment.

    Returns
    -------
    frozenset of Local
        The free locals of the callback and those bindings.
    """
    return frozenset(free_locals((function, *group)))


def _closure_captures(value: RuntimeClosure) -> Iterator[tuple[Local, HeldValue]]:
    """Yield the bindings read by a closure or one of its local definitions.

    Parameters
    ----------
    value : RuntimeClosure
        A closure built in a lexical environment.

    Yields
    ------
    tuple[Local, HeldValue]
        A free local and the value the closure holds for it.
    """
    free = _kernel_free_locals(value.function, value.group)
    for local, item in value.environment.items():
        if local in free:
            yield local, item


def _map_tensors(
    value: HeldValue,
    replace: Callable[[torch.Tensor], torch.Tensor],
    *,
    all_tensors: bool = False,
) -> HeldValue:
    """A machine value with every real or complex tensor it holds replaced.

    Products, records, variants, constructed values and the environments
    of closures are traversed, so the tensors a function closed over at
    any depth are found.

    Parameters
    ----------
    value : HeldValue
        The value.
    replace : Callable[[torch.Tensor], torch.Tensor]
        The replacement of each floating tensor.

    Returns
    -------
    HeldValue
        The value with the replacements.
    """
    if isinstance(value, torch.Tensor):
        if all_tensors or value.is_floating_point() or value.is_complex():
            return replace(value)
        return value
    if isinstance(value, tuple):
        return tuple(
            _map_tensors(item, replace, all_tensors=all_tensors) for item in value
        )
    if isinstance(value, RuntimeRecord):
        return value.rebound(
            values=tuple(
                _map_tensors(item, replace, all_tensors=all_tensors)
                for item in value.values
            )
        )
    if isinstance(value, RuntimeVariant | RuntimeInjection):
        return value.rebound(
            payload=_map_tensors(value.payload, replace, all_tensors=all_tensors)
        )
    if isinstance(value, RuntimeConstructor):
        return value.rebound(
            fields=tuple(
                _map_tensors(item, replace, all_tensors=all_tensors)
                for item in value.fields
            )
        )
    if isinstance(value, RuntimeClosure):
        environment = value.environment
        if all_tensors:
            environment = dict(_closure_captures(value))
        return value.rebound(
            environment={
                local: _map_tensors(item, replace, all_tensors=all_tensors)
                for local, item in environment.items()
            }
        )
    return value


_CALLBACK_LITERALS: ContextVar[tuple[Evaluator, dict[LiteralValue, object]] | None] = (
    ContextVar("qiec_callback_literals", default=None)
)


class _MachineFunction(QiecModel):
    """A function value of the machine, as a kernel's implementation calls it.

    Parameters
    ----------
    machine
        The machine that runs the function's body.
    closure
        The function value.
    held
        The distinct real and complex tensors the closure holds, at any
        depth of its environment.
    """

    machine: Evaluator = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    closure: RuntimeClosure = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    held: tuple[torch.Tensor, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    all_tensors: bool = False

    @property
    def parameters(self) -> tuple[torch.Tensor, ...]:
        """The tensors the function reads besides its argument.

        Returns
        -------
        tuple[torch.Tensor, ...]
            The held tensors.
        """
        return self.held

    def __call__(
        self, argument: StructureValue, parameters: tuple[torch.Tensor, ...]
    ) -> StructureValue:
        """Run the function's body on an argument.

        Parameters
        ----------
        argument : StructureValue
            The argument.
        parameters : tuple[torch.Tensor, ...]
            Tensors read in place of the held ones.

        Returns
        -------
        StructureValue
            The body's result.

        Raises
        ------
        EvaluationError
            If the body's result is not a first-order value of numbers.
        """
        closure = self.closure
        if parameters is not self.held:
            replacement = {
                id(old): new for old, new in zip(self.held, parameters, strict=True)
            }
            rebound = _map_tensors(
                closure,
                lambda tensor: replacement[id(tensor)],
                all_tensors=self.all_tensors,
            )
            assert isinstance(rebound, RuntimeClosure)
            closure = rebound
        environment = closure.bindings().bind(closure.function.parameter, argument)
        token = _CALLBACK_LITERALS.set((self.machine, {})) if self.all_tensors else None
        try:
            result = self.machine._drive_computation(
                closure.function.body, environment, [], ()
            )
        finally:
            if token is not None:
                _CALLBACK_LITERALS.reset(token)
        if not isinstance(result, torch.Tensor | tuple | RuntimeRecord):
            raise EvaluationError(
                f"the function {closure.function.name!r} returns a value that is "
                "not a first-order value of numbers"
            )
        return result


def machine_function(
    machine: Evaluator, closure: RuntimeClosure, *, all_tensors: bool = False
) -> KernelFunction:
    """A closure of the machine as a kernel's function operand.

    Parameters
    ----------
    machine : Evaluator
        The machine.
    closure : RuntimeClosure
        The function value.
    all_tensors : bool
        Include nonfloating captures for callbacks that replay on new inputs.

    Returns
    -------
    KernelFunction
        The function, with the closure's tensors as its parameters.
    """
    found: dict[int, torch.Tensor] = {}

    def note(tensor: torch.Tensor) -> torch.Tensor:
        """Record a runtime tensor whose axes may vary across positions.

        Parameters
        ----------
        tensor : torch.Tensor
            The tensor to collect by identity.

        Returns
        -------
        torch.Tensor
            The original tensor.
        """
        found.setdefault(id(tensor), tensor)
        return tensor

    _map_tensors(closure, note, all_tensors=all_tensors)
    return _MachineFunction(
        machine=machine,
        closure=closure,
        held=tuple(found.values()),
        all_tensors=all_tensors,
    )


def _kernel_value(
    kernel: TensorKernel,
    operands: tuple[KernelOperand, ...],
    numbers: NumberDomain,
) -> object:
    """Run a tensor kernel and hold its result as the machine holds its type.

    Parameters
    ----------
    kernel : TensorKernel
        The application.
    operands : tuple[KernelOperand, ...]
        The evaluated operands.
    numbers : NumberDomain
        The run's number domain.

    Returns
    -------
    object
        A tensor, a tuple for a product result, or a record.

    Raises
    ------
    KernelFailure
        If an exact run uses a floating-only kernel, or the kernel has no
        value for its input.
    """
    if numbers.is_exact and not kernel_spec(kernel.kernel).exact:
        raise KernelFailure(
            f"kernel:{kernel.kernel}:exact",
            f"{kernel.kernel} computes in floating point and has no exact "
            "rational evaluation",
        )
    options = host_options(
        kernel.options,
        lambda term: _extent(PlateAxis(name=f"{kernel.kernel} option", size=term)),
    )
    try:
        result = run_kernel(kernel.kernel, operands, options)
    except KernelAbort as error:
        raise KernelFailure(error.code, error.message) from error
    if isinstance(kernel.result_type, RecordType):
        assert isinstance(result, tuple)
        return RuntimeRecord(
            labels=tuple(field.label for field in kernel.result_type.row.fields),
            values=result,
        )
    return result


def _stacked(
    items: list[object], result_type: TypeExpr, domain: NumberDomain
) -> object:
    """Entries along a new outermost axis, as the machine holds the tensor.

    Parameters
    ----------
    items : list[object]
        The entries, in order.
    result_type : TypeExpr
        The tensor's type.
    domain : NumberDomain
        The run's numbers.

    Returns
    -------
    object
        A stacked tensor when the element type is numeric, nested tuples
        otherwise.

    Raises
    ------
    EvaluationError
        If numeric entries are not tensors of one shape, or an empty
        tensor's shape is not static.
    """
    kind = number_kind(result_type)
    if kind is None:
        return tuple(items)
    if not items:
        shape = static_shape(result_type)
        if shape is None:
            raise EvaluationError("an empty tensor needs a literal shape")
        return domain.zeros(shape, kind)
    tensors = [_tensor_operand(item, "a tensor of numbers") for item in items]
    try:
        return torch.stack(tensors)
    except RuntimeError as error:
        raise EvaluationError(f"tensor entries differ in shape: {error}") from error


def _broadcast_selection(
    selection: SlicedSelection,
    source: torch.Tensor,
    indices: tuple[Local, ...],
    extents: tuple[int, ...],
) -> torch.Tensor:
    """Align a checked selection with the table's broadcast axes.

    Parameters
    ----------
    selection : SlicedSelection
        The direct selection and the indices that read it.
    source : torch.Tensor
        The selection's tensor, with checked leading extents.
    indices, extents : tuple
        The table's binders and their extents, in output order.

    Returns
    -------
    torch.Tensor
        The selected axes in table order, with singleton axes for unused
        binders and the entry's own axes last.
    """
    axes = tuple(indices.index(index) for index in selection.indices)
    for dim, axis in enumerate(axes):
        if source.shape[dim] != extents[axis]:
            source = source.narrow(dim, 0, extents[axis])
    order = (
        *sorted(range(len(axes)), key=axes.__getitem__),
        *range(len(axes), source.ndim),
    )
    if order != tuple(range(source.ndim)):
        source = source.permute(order)
    shape = (
        *(extent if axis in axes else 1 for axis, extent in enumerate(extents)),
        *source.shape[len(axes) :],
    )
    return source if tuple(source.shape) == shape else source.reshape(shape)


def _comprehension_extent(value: Comprehension) -> int:
    """The literal extent of a comprehension's index.

    Parameters
    ----------
    value : Comprehension
        The comprehension.

    Returns
    -------
    int
        Its extent.
    """
    return _extent(PlateAxis(name="comprehension", size=value.extent))


def _element_type(result_type: TypeExpr) -> TypeExpr:
    """The type of a comprehension's entries.

    Parameters
    ----------
    result_type : TypeExpr
        The comprehension's type.

    Returns
    -------
    TypeExpr
        The element type of a tensor type, the type itself otherwise.
    """
    split = tensor_shape(result_type)
    return result_type if split is None else split[0]


def _gathers_host_entries(
    value: Comprehension, records: _RecordLayouts, *, laws: bool
) -> bool:
    """Whether a comprehension reads, at its index, an entry held as a host value.

    A tensor of values with no tensor form (`_tabulable`) is a tuple of
    host values, and a table cannot select from a tuple by its index. A
    comprehension whose body selects such an entry by its index is
    evaluated an index at a time. The indices of a comprehension nested in
    the body count as its own: a table takes a nested comprehension that
    reads its indices as further axes of one table (`hoist_tables`), so a
    selection by the nested indices is a selection by the table's. A
    selection index varies with the table's axes when it reads any local
    that does (`_varying_locals`): an index, a ``let`` bound to a value
    that reads one, or a fold's accumulator that starts from or steps by
    one. Decoding a position to a host value or reading its ordinal
    also needs an individual index, even if the comprehension ultimately
    returns numbers.

    Parameters
    ----------
    value : Comprehension
        The comprehension.
    records : _RecordLayouts
        The nominal records in scope, by type.
    laws : bool
        Whether laws are computed in tensors.

    Returns
    -------
    bool
        ``True`` when a selection in the body reads a host entry at an
        index that varies with the comprehension's or a nested one's.
    """
    _, body = comprehension_axes(value)
    varying = _varying_locals(value)
    for node in nodes(body):
        if isinstance(node, Gather):
            if varying & reads(node.index) and not _tabulable(
                node.result_type, records, laws=laws
            ):
                return True
        elif isinstance(node, FromOrdinal | Ordinal):
            element = (
                node.axis
                if isinstance(node, Ordinal)
                else _element_type(node.result_type)
            )
            if (
                element != BOOL
                and fin_extent(element) is None
                and varying & reads(node.value)
            ):
                return True
    return False


def _varying_locals(value: Comprehension) -> frozenset[Local]:
    """The locals of a comprehension whose values vary with its table's axes.

    The table's axes are the comprehension's indices and those of every
    comprehension nested in its body, which `hoist_tables` fuses into the
    same table. A local bound in the body varies when the value it is
    bound to reads a local that varies: a ``let`` by its value, a fold's
    or scan's accumulator by its initial value and its step. A fold's own
    index is a single position at each step, the same at every entry of
    the table, so it varies only through the locals it is read with.

    Parameters
    ----------
    value : Comprehension
        The comprehension.

    Returns
    -------
    frozenset[Local]
        The varying locals.
    """
    _, body = comprehension_axes(value)
    varying: set[Local] = set()
    sources: list[tuple[Local, tuple[Value, ...]]] = []
    for node in (value, *nodes(body)):
        if isinstance(node, Comprehension):
            varying.update(axis.binder for axis in comprehension_axes(node)[0])
        elif isinstance(node, LetBinding):
            sources.append((node.binder, (node.value,)))
        elif isinstance(node, IndexFold | IndexScan):
            sources.append((node.binders[0], (node.initial, node.body)))
    changed = True
    while changed:
        changed = False
        for local, read in sources:
            if local not in varying and any(varying & reads(part) for part in read):
                varying.add(local)
                changed = True
    return frozenset(varying)


def _tabulable(type_: TypeExpr, records: _RecordLayouts, *, laws: bool) -> bool:
    """Whether values of a type are held by tensors of one layout at every index.

    Numbers, tensors of them, products, and records of such values are.
    A law is when its backend computes in tensors. A string, a variant,
    a family of several constructors, or a function is a host value whose
    content, or whose shape of payload, varies with the index, so a table
    of them is a tuple of host values, built an index at a time.

    Parameters
    ----------
    type_ : TypeExpr
        The type.
    records : _RecordLayouts
        The nominal records in scope, by type.
    laws : bool
        Whether laws are computed in tensors.

    Returns
    -------
    bool
        ``True`` when a table of the type's values has a tensor form.
    """
    if type_ == UNIT or number_kind(type_) is not None:
        return True
    split = tensor_shape(type_)
    if split is not None:
        return _tabulable(split[0], records, laws=laws)
    if sampled_element(type_) is not None:
        return laws
    if isinstance(type_, RecordType):
        return type_.row.closed and all(
            _tabulable(field.type, records, laws=laws) for field in type_.row.fields
        )
    if isinstance(type_, TypeApplication):
        if _product_application(type_):
            return all(
                _tabulable(cast(TypeExpr, item), records, laws=laws)
                for item in type_.arguments
            )
        record = None if type_.arguments else records.get(type_.constructor)
        if record is not None:
            return all(
                _tabulable(field.type, records, laws=laws) for field in record.fields
            )
    return False


def _empty_table(extents: tuple[int, ...]) -> tuple[object, ...]:
    """The nested tuples of a table of non-numeric entries with no entry.

    Parameters
    ----------
    extents : tuple[int, ...]
        The table's extents, one of them zero.

    Returns
    -------
    tuple[object, ...]
        The table.
    """
    if extents[0] == 0:
        return ()
    return tuple(_empty_table(extents[1:]) for _ in range(extents[0]))


def _refused_entry() -> ValueError:
    """The refusal of a table one of whose entries is refused.

    Returns
    -------
    ValueError
        The error a run at one position raises, which a sampler reads as
        a position of zero density.
    """
    return ValueError(
        "an entry of a comprehension is refused: a value at one of its indices "
        "lies outside its family's support"
    )


class _TensorEntry(ValueModel):
    """An entry, or a part of one, that is a tensor."""


class _ItemsEntry(ValueModel):
    """An entry that is a tuple of values.

    Parameters
    ----------
    items : tuple[_EntryLayout, ...]
        How each item is held.
    """

    items: tuple[_EntryLayout, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _RecordEntry(ValueModel):
    """An entry that is a constructor value.

    Parameters
    ----------
    constructor : ConstructorId
        The constructor.
    static_arguments : tuple[StaticArgument, ...]
        Its telescope instantiation.
    result_type : TypeExpr
        The family type the value inhabits.
    fields : tuple[_EntryLayout, ...]
        How each field is held.
    """

    constructor: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    static_arguments: tuple[StaticArgument, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    fields: tuple[_EntryLayout, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _ConstantEntry(ValueModel):
    """A part of an entry that is one host scalar at every index.

    Parameters
    ----------
    value : bool | int | float | str | None
        The scalar.
    """

    value: bool | int | float | str | None = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


class _DistributionEntry(ValueModel):
    """An entry that is a distribution.

    Parameters
    ----------
    backend : DistributionBackend
        What samples and scores it.
    numbers : NumberDomain
        The run's numbers.
    family : str
        Its family.
    batch : tuple[int, ...]
        Its plate's batch extents.
    event : tuple[int, ...]
        Its plate's extended event extents.
    ranks : tuple[tuple[str, int], ...]
        Each parameter's own tensor rank.
    natural : tuple[int, ...]
        The family's own event extents.
    arguments : tuple[tuple[str, _EntryLayout], ...]
        Each argument's name and how it is held, in order.
    """

    backend: DistributionBackend = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    numbers: NumberDomain = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    family: str
    batch: tuple[int, ...]
    event: tuple[int, ...]
    ranks: tuple[tuple[str, int], ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    natural: tuple[int, ...]
    arguments: tuple[tuple[str, _EntryLayout], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


class _LabeledEntry(ValueModel):
    """An entry that is a record of labeled fields.

    Parameters
    ----------
    labels : tuple[str, ...]
        The field labels, in canonical order.
    fields : tuple[_EntryLayout, ...]
        How each field is held.
    """

    labels: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    fields: tuple[_EntryLayout, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _VariantEntry(ValueModel):
    """An entry that is one alternative of a variant.

    Parameters
    ----------
    label : str
        The alternative, one at every index.
    payload : _EntryLayout
        How the value it carries is held.
    """

    label: str
    payload: _EntryLayout = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _InjectionEntry(ValueModel):
    """An entry that is an element of one summand of a positional sum.

    Parameters
    ----------
    position : int
        The summand, one at every index.
    payload : _EntryLayout
        How the summand's element is held.
    """

    position: int
    payload: _EntryLayout = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type _EntryLayout = (
    _TensorEntry
    | _ItemsEntry
    | _RecordEntry
    | _LabeledEntry
    | _VariantEntry
    | _InjectionEntry
    | _ConstantEntry
    | _DistributionEntry
)
"""How the tensors of an entry make the entry."""


def _packable_entry(
    value: object,
) -> tuple[tuple[torch.Tensor, ...], _EntryLayout] | None:
    """The tensors of a value and how they make it, if it is made of tensors.

    Parameters
    ----------
    value : object
        A machine value.

    Returns
    -------
    tuple[tuple[torch.Tensor, ...], _EntryLayout] | None
        Its tensors, in order, and its layout; ``None`` for a value with a
        part that is not a tensor, a tuple, a record, a variant, a
        constructor value, a distribution, or a host scalar.
    """
    if isinstance(value, torch.Tensor):
        return (value,), _TensorEntry()
    if value is None or isinstance(value, bool | int | float | str):
        return (), _ConstantEntry(value=value)
    if isinstance(value, RuntimeDistribution):
        leaves: list[torch.Tensor] = []
        arguments: list[tuple[str, _EntryLayout]] = []
        for name in sorted(value.arguments):
            packed = _packable_entry(value.arguments[name])
            if packed is None:
                return None
            leaves.extend(packed[0])
            arguments.append((name, packed[1]))
        return tuple(leaves), _DistributionEntry(
            backend=value.backend,
            numbers=value.numbers,
            family=value.family,
            batch=value.batch,
            event=value.event,
            ranks=tuple(sorted(value.ranks.items())),
            natural=value.natural,
            arguments=tuple(arguments),
        )
    if isinstance(value, RuntimeVariant):
        carried = _packable_entry(value.payload)
        if carried is None:
            return None
        return carried[0], _VariantEntry(label=value.label, payload=carried[1])
    if isinstance(value, RuntimeInjection):
        carried = _packable_entry(value.payload)
        if carried is None:
            return None
        return carried[0], _InjectionEntry(position=value.position, payload=carried[1])
    parts: tuple[object, ...]
    if isinstance(value, tuple):
        parts = value
    elif isinstance(value, RuntimeConstructor):
        parts = value.fields
    elif isinstance(value, RuntimeRecord):
        parts = value.values
    else:
        return None
    held: list[torch.Tensor] = []
    layouts: list[_EntryLayout] = []
    for part in parts:
        packed = _packable_entry(part)
        if packed is None:
            return None
        held.extend(packed[0])
        layouts.append(packed[1])
    if isinstance(value, RuntimeRecord):
        return tuple(held), _LabeledEntry(labels=value.labels, fields=tuple(layouts))
    if isinstance(value, RuntimeConstructor):
        return tuple(held), _RecordEntry(
            constructor=value.constructor,
            static_arguments=value.static_arguments,
            result_type=value.result_type,
            fields=tuple(layouts),
        )
    return tuple(held), _ItemsEntry(items=tuple(layouts))


def _packed_entry(value: object) -> tuple[tuple[torch.Tensor, ...], _EntryLayout]:
    """The tensors of an entry of a table and how they make it.

    Parameters
    ----------
    value : object
        The entry.

    Returns
    -------
    tuple[tuple[torch.Tensor, ...], _EntryLayout]
        Its tensors, in order, and its layout.

    Raises
    ------
    KernelFailure
        With code ``tabulation:host-entry`` for an entry with a part, a
        distribution or a function say, that no tensor holds.
    """
    packed = _packable_entry(value)
    if packed is None:
        raise KernelFailure(
            "tabulation:host-entry",
            f"a comprehension's entries hold {type(value).__name__} values, which "
            "no tensor holds; tabulate the numbers they are built from instead",
        )
    return packed


def _entry_of(layout: _EntryLayout, leaves: Iterator[torch.Tensor]) -> object:
    """An entry from its tensors.

    Parameters
    ----------
    layout : _EntryLayout
        How the tensors make it.
    leaves : Iterator[torch.Tensor]
        Its tensors, in order; those it takes are consumed.

    Returns
    -------
    object
        The entry.
    """
    if isinstance(layout, _TensorEntry):
        return next(leaves)
    if isinstance(layout, _ConstantEntry):
        return layout.value
    if isinstance(layout, _ItemsEntry):
        return tuple(_entry_of(item, leaves) for item in layout.items)
    if isinstance(layout, _LabeledEntry):
        return RuntimeRecord(
            labels=layout.labels,
            values=tuple(_entry_of(field, leaves) for field in layout.fields),
        )
    if isinstance(layout, _VariantEntry):
        return RuntimeVariant(
            label=layout.label, payload=_entry_of(layout.payload, leaves)
        )
    if isinstance(layout, _InjectionEntry):
        return RuntimeInjection(
            position=layout.position, payload=_entry_of(layout.payload, leaves)
        )
    if isinstance(layout, _DistributionEntry):
        return RuntimeDistribution(
            backend=layout.backend,
            numbers=layout.numbers,
            family=layout.family,
            arguments={
                name: _entry_of(argument, leaves) for name, argument in layout.arguments
            },
            batch=layout.batch,
            event=layout.event,
            ranks=dict(layout.ranks),
            natural=layout.natural,
        )
    return RuntimeConstructor(
        constructor=layout.constructor,
        static_arguments=layout.static_arguments,
        fields=tuple(_entry_of(field, leaves) for field in layout.fields),
        result_type=layout.result_type,
    )


def _unpacked_table(
    leaves: tuple[torch.Tensor, ...], layout: _EntryLayout, extents: tuple[int, ...]
) -> object:
    """A table as the machine holds it, from the tensors of its entries.

    Parameters
    ----------
    leaves : tuple[torch.Tensor, ...]
        The tensors of the entries, the table's axes leading each.
    layout : _EntryLayout
        How the tensors of an entry make it.
    extents : tuple[int, ...]
        The table's extents.

    Returns
    -------
    object
        The tensor itself for entries that are tensors; nested tuples of
        the entries, one level per axis, otherwise.
    """
    if isinstance(layout, _TensorEntry):
        return leaves[0]
    if not extents:
        return _entry_of(layout, iter(leaves))
    return tuple(
        _unpacked_table(tuple(leaf[index] for leaf in leaves), layout, extents[1:])
        for index in range(extents[0])
    )


_TABLES: InstanceTable[
    QiecModule,
    tuple[
        Mapping[ComputationId, NamedComputation],
        Mapping[HandlerId, HandlerDef],
        frozenset[str],
    ],
] = InstanceTable()
"""The lookup tables of each module an evaluator has run."""


def _module_tables(
    module: QiecModule,
) -> tuple[
    Mapping[ComputationId, NamedComputation],
    Mapping[HandlerId, HandlerDef],
    frozenset[str],
]:
    """A module's computations and handlers by identity, built once.

    A module is immutable, so an evaluator built for it reads the tables
    of every earlier one rather than walking the module again.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    tuple
        The computations by identity, the handler declarations by
        identity, and the names of its native distribution families.
    """
    tables = _TABLES.get(module)
    if tables is None:
        tables = (
            MappingProxyType({item.id: item for item in module.computations}),
            MappingProxyType({item.id: item for item in module.handlers}),
            frozenset(item.name for item in module.distribution_families),
        )
        _TABLES[module] = tables
    return tables


def _row_labels(type_: TypeExpr) -> tuple[str, ...]:
    """The labels of the closed row of a record or variant type.

    Parameters
    ----------
    type_ : TypeExpr
        The type, whose row specialization has closed.

    Returns
    -------
    tuple[str, ...]
        The row's labels, in canonical order.

    Raises
    ------
    EvaluationError
        If the type is not a record or variant type over a closed row.
    """
    if not isinstance(type_, RecordType | VariantType) or not type_.row.closed:
        raise EvaluationError(
            "a row operation reached the machine at a type whose row is not closed"
        )
    return type_.row.labels


def element_tree(axis: TypeExpr, held: object, registry: KernelRegistry) -> ElementTree:
    """The structure of one run-time element of a finite type.

    Parameters
    ----------
    axis : TypeExpr
        The type.
    held : object
        The element as the machine holds it.
    registry : KernelRegistry
        The declarations in scope.

    Returns
    -------
    ElementTree
        The element's tree, the form its position is read from
        ([`element_ordinal`][quivers.qiec.axes.element_ordinal]).

    Raises
    ------
    EvaluationError
        If the value is not held as an element of the type.
    """
    if fin_extent(axis) is not None or axis == BOOL:
        # held_element returns host scalars when it has no number domain.
        scalar = (
            held
            if isinstance(held, int)
            else _tensor_operand(held, "an element").item()
        )
        if axis == BOOL:
            return ElementTree(kind="bool", head="true" if scalar else "false")
        return ElementTree(kind="position", head=str(int(scalar)))
    if axis == UNIT:
        return ElementTree(kind="unit")
    components = product_components(axis)
    if components is not None and isinstance(held, tuple):
        return ElementTree(
            kind="tuple",
            parts=tuple(
                element_tree(component, item, registry)
                for component, item in zip(components, held, strict=True)
            ),
        )
    if isinstance(axis, RecordType) and isinstance(held, RuntimeRecord):
        return ElementTree(
            kind="record",
            labels=axis.row.labels,
            parts=tuple(
                element_tree(field.type, held.field(field.label), registry)
                for field in axis.row.fields
            ),
        )
    if isinstance(axis, VariantType) and isinstance(held, RuntimeVariant):
        payload = {field.label: field.type for field in axis.row.fields}
        return ElementTree(
            kind="variant",
            head=held.label,
            parts=(element_tree(payload[held.label], held.payload, registry),),
        )
    summands = sum_summands(axis)
    if summands is not None and isinstance(held, RuntimeInjection):
        return ElementTree(
            kind="injection",
            head=str(held.position),
            parts=(
                element_tree(
                    cast(TypeExpr, summands[held.position]),
                    held.payload,
                    registry,
                ),
            ),
        )
    if isinstance(axis, TypeApplication) and isinstance(held, RuntimeConstructor):
        family = family_of(axis, registry)
        constructor = registry.constructors[held.constructor]
        assert family is not None, "a constructor value inhabits a family"
        fields = constructor_field_types(family, constructor, axis)
        return ElementTree(
            kind="constructor",
            head=constructor.name,
            parts=tuple(
                element_tree(field, item, registry)
                for field, item in zip(fields, held.fields, strict=True)
            ),
        )
    raise EvaluationError(
        f"a value held as {type(held).__name__} is not an element of "
        f"{render_axis(axis)}"
    )


def held_element(
    axis: TypeExpr,
    tree: ElementTree,
    registry: KernelRegistry,
    numbers: NumberDomain | None,
) -> object:
    """One element of a finite type, as the machine holds it.

    This is the element `from_int` decodes at a position, and the element
    a host gives as its position: one value form for every entry that
    reads an element by its ordinal (`element_at`).

    Parameters
    ----------
    axis : TypeExpr
        The type.
    tree : ElementTree
        The element's structure.
    registry : KernelRegistry
        The declarations in scope.
    numbers : NumberDomain or None
        The run's numbers, which hold a Boolean and a position; None keeps
        them as Python values.

    Returns
    -------
    object
        The element: a Boolean, a position, unit, a tuple, a record, a
        variant, an injection, or a constructor value.

    Raises
    ------
    EvaluationError
        If the type's elements have no value form, as an index sort's
        terms do not.
    """
    if tree.kind == "bool":
        truth = tree.head == "true"
        return truth if numbers is None else machine_value(BOOL, truth, numbers)
    if tree.kind == "position":
        position = int(tree.head)
        return position if numbers is None else machine_value(INT, position, numbers)
    if tree.kind == "unit":
        return None
    if tree.kind == "tuple":
        components = product_components(axis)
        assert components is not None, "a tuple element is a product's"
        return tuple(
            held_element(component, part, registry, numbers)
            for component, part in zip(components, tree.parts, strict=True)
        )
    if tree.kind == "record" and isinstance(axis, RecordType):
        return RuntimeRecord(
            labels=axis.row.labels,
            values=tuple(
                held_element(field.type, part, registry, numbers)
                for field, part in zip(axis.row.fields, tree.parts, strict=True)
            ),
        )
    if tree.kind == "variant" and isinstance(axis, VariantType):
        payload = {field.label: field.type for field in axis.row.fields}
        return RuntimeVariant(
            label=tree.head,
            payload=held_element(payload[tree.head], tree.parts[0], registry, numbers),
        )
    summands = sum_summands(axis)
    if tree.kind == "injection" and summands is not None:
        position = int(tree.head)
        return RuntimeInjection(
            position=position,
            payload=held_element(
                cast(TypeExpr, summands[position]), tree.parts[0], registry, numbers
            ),
        )
    if tree.kind == "constructor" and isinstance(axis, TypeApplication):
        family = family_of(axis, registry)
        assert family is not None, "a constructor element is a family's"
        for identity in family.constructors:
            constructor = registry.constructors[identity]
            if constructor.name != tree.head:
                continue
            fields = constructor_field_types(family, constructor, axis)
            return RuntimeConstructor(
                constructor=identity,
                static_arguments=axis.arguments,
                fields=tuple(
                    held_element(field, part, registry, numbers)
                    for field, part in zip(fields, tree.parts, strict=True)
                ),
                result_type=axis,
            )
    raise EvaluationError(f"the elements of {render_axis(axis)} have no value form")


class Evaluator:
    """Execute QIEC computations with explicit runtime attachments.

    Parameters
    ----------
    attachments
        The host values and handlers available; empty by default.
    handler_manifest
        Checked handler definitions every attached handler must match
        exactly on each :meth:`evaluate`, or ``None`` to skip that check
        there; :meth:`evaluate_checked` always derives a manifest from
        its registry.
    trace_hook
        Called with each execution event's name and payload, or ``None``
        for no tracing.
    module
        The module whose named computations calls resolve to and whose
        authored handlers ``handle`` may install without an attachment,
        or ``None`` when the computation calls nothing and installs only
        attached handlers.
    fuel
        The number of machine steps a run may take before failing with
        :class:`FuelExhaustedError`, or ``None`` for no bound.
    type_validator
        Supplies the host validator for a type at an authored handler's
        boundaries: the values it is resumed with, the handled
        computation's result, and its answer. ``None`` accepts every host
        value there, which is sound for values that only ever flowed
        through checked terms.
    """

    def __init__(
        self,
        attachments: RuntimeAttachments | None = None,
        *,
        handler_manifest: HandlerManifest | None = None,
        trace_hook: EvaluationTraceHook | None = None,
        module: QiecModule | None = None,
        fuel: int | None = None,
        type_validator: Callable[[TypeExpr], RuntimeValidator | None] | None = None,
    ) -> None:
        self.attachments = attachments or RuntimeAttachments()
        self.numbers = self.attachments.numbers
        self.distributions = self.attachments.distributions
        self._literals: dict[LiteralValue, object] = {}
        self._bind_reads: OrderedDict[int, tuple[Computation, tuple[Local, ...]]] = (
            OrderedDict()
        )
        self.handler_manifest = handler_manifest
        self.trace_hook = trace_hook
        # Only the built-in recorder can delay an event past tensor work.
        self._passive_trace = False
        # A named run may reuse static call events only after it has actually
        # lowered the entire entry (possibly under a forwarding call).
        self._entry_region: Computation | None = None
        self.fuel = fuel
        self._type_validator = type_validator
        self._computations: Mapping[ComputationId, NamedComputation] = {}
        self._pure_callees: set[ComputationId] = set()
        self._pure_records: _RecordLayouts | None = None
        self._module = module
        self._registry: KernelRegistry | None = None
        self._operation_telescopes = {
            operation.id: operation.telescope
            for effect in (() if module is None else module.effects)
            for operation in effect.operations
        }
        self._handler_definitions: Mapping[HandlerId, HandlerDef] = {}
        self._native_families: frozenset[str] = frozenset()
        self._declared_families: Mapping[str, DeclaredFamily] = (
            {} if module is None else declared_family_table(module)
        )
        self._bijectors: Mapping[str, BijectorEntry] = (
            {} if module is None else declared_bijector_table(module)
        )
        # Every family a law of the module may name, its own declarations
        # included, so a declared law under a wrapper reads its axes too.
        self._family_registry: Mapping[str, DistributionFamily] = ChainMap(
            {name: item.contract for name, item in self._declared_families.items()},
            FAMILIES,
        )
        if module is not None:
            (
                self._computations,
                self._handler_definitions,
                self._native_families,
            ) = _module_tables(module)
        self._run_serial = 0
        self._steps = 0
        self._call_serial = 0
        self._instance_serial = 0
        self._iteration_serial = 0
        self._return_serials: dict[HandlerId, int] = {}
        self._fills: dict[str, Value] = {}
        self._filled: dict[int, tuple[HoleClosure, HeldValue]] = {}
        self._holes_live = False
        self._suspension: Suspension | None = None

    def _record_layouts(self) -> _RecordLayouts:
        """Resolve exact ordinary record layouts once per evaluator.

        Returns
        -------
        mapping
            The checked singleton type references and their constructors.
        """
        if self._pure_records is None:
            module = self._module
            self._pure_records = (
                _record_layouts(
                    module.families, {item.id: item for item in module.constructors}
                )
                if module is not None
                else {}
            )
        return self._pure_records

    def _emit_trace(self, event: str, detail: Mapping[str, object]) -> None:
        """Report one execution event, when a hook is installed.

        Parameters
        ----------
        event : str
            The event name.
        detail : Mapping[str, object]
            Its payload.
        """
        if self.trace_hook is not None:
            self.trace_hook(event, detail)

    def evaluate(
        self,
        computation: Computation,
        environment: Mapping[Local, object] | None = None,
    ) -> object:
        """Evaluate a closed or explicitly supplied computation.

        Parameters
        ----------
        computation : Computation
            The computation to run.
        environment : Mapping[Local, object] or None
            Values for the computation's free locals. None means it is
            closed.

        Returns
        -------
        object
            What the computation produced.

        Raises
        ------
        EvaluationError
            If a request reaches no handler, a handler is missing from
            the manifest, a resumption exceeds its grade, or a host value
            fails validation.
        """
        if self.handler_manifest is not None:
            self._validate_handler_manifest(self.handler_manifest)
        self._registry = None
        self._begin_run()
        self._arm_holes(computation)
        stack: list[_Frame] = []
        try:
            result = self._drive_computation(
                computation,
                Scope(self._machine_environment(environment)),
                stack,
                (),
            )
        except _HostUnwind as unwind:
            self._drop_stack(tuple(stack))
            raise EvaluationError(
                "a value reached a host delimiter no resumption was waiting on"
            ) from unwind
        except _HoleNeededInHost as needed:
            self._drop_stack(tuple(stack))
            return Indeterminate(needed=needed.closure, closures=(needed.closure,))
        except BaseException:
            self._drop_stack(tuple(stack))
            raise
        return self._finish(result)

    def evaluate_checked(
        self,
        computation: Computation,
        registry: KernelRegistry,
        environment: Mapping[Local, object] | None = None,
    ) -> object:
        """Kernel-check a computation and fail closed on handler attachments.
        Parameters
        ----------
        computation : Computation
            The computation to run.
        registry : KernelRegistry
            Declarations to check it against.
        environment : Mapping[Local, object] or None
            Values for its free locals.

        Returns
        -------
        object
            What the computation produced.

        Raises
        ------
        KernelError
            If the computation does not check.
        EvaluationError
            If execution fails, as in `evaluate`.
        """
        runtime_environment = self._machine_environment(environment)
        context = CheckContext()
        for local in runtime_environment:
            context = context.extend(local)
        infer_computation(
            computation,
            registry,
            context,
        )
        return self.evaluate_validated(computation, registry, runtime_environment)

    def evaluate_validated(
        self,
        computation: Computation,
        registry: KernelRegistry,
        environment: Mapping[Local, object] | None = None,
    ) -> object:
        """Run a computation a module validation has already checked.

        `validate_module` checks every body of a module against its
        registry; a caller holding that registry runs such a body
        without checking it again. The handler manifest is still held
        against the attachments.

        Parameters
        ----------
        computation : Computation
            The computation to run, a body of the validated module.
        registry : KernelRegistry
            The registry the module validated against.
        environment : Mapping[Local, object] or None
            Values for its free locals.

        Returns
        -------
        object
            What the computation produced.

        Raises
        ------
        EvaluationError
            If execution fails, as in `evaluate`.
        """
        runtime_environment: Scope[Local, HeldValue] = Scope.of(environment or {})
        manifest = HandlerManifest.from_registry(registry)
        self._validate_handler_manifest(manifest)
        self._registry = registry
        self._begin_run()
        self._arm_holes(computation)
        stack: list[_Frame] = []
        try:
            result = self._drive_computation(
                computation,
                runtime_environment,
                stack,
                (),
            )
        except _HoleNeededInHost as needed:
            self._drop_stack(tuple(stack))
            return Indeterminate(needed=needed.closure, closures=(needed.closure,))
        except BaseException:
            self._drop_stack(tuple(stack))
            raise
        return self._finish(result)

    def evaluate_value(
        self,
        value: Value,
        environment: Mapping[Local, object] | None = None,
    ) -> object:
        """Erase and evaluate a checked QIEC value.
        Parameters
        ----------
        value : Value
            The value to evaluate.
        environment : Mapping[Local, object] or None
            Values for its free locals.

        Returns
        -------
        object
            The value as the machine holds it, or an `Indeterminate` when
            the value needs a hole with no filling.
        """
        self._arm_holes(value)
        try:
            return self._value(value, self._machine_environment(environment))
        except _HoleNeeded as needed:
            return Indeterminate(needed=needed.closure, closures=(needed.closure,))

    def _machine_environment(
        self, environment: Mapping[Local, object] | None
    ) -> dict[Local, HeldValue]:
        """Host values for free locals, as the machine holds them.

        Parameters
        ----------
        environment : Mapping[Local, object] or None
            Host values by local.

        Returns
        -------
        dict[Local, HeldValue]
            Each value converted by its local's type, so a number given as
            a Python scalar or a nested list becomes a tensor of the run's
            dtype and a tensor keeps its gradient.
        """
        return {
            local: machine_value(local.type, value, self.numbers)
            for local, value in (environment or {}).items()
        }

    def _value(self, value: Value, environment: Mapping[Local, object]) -> object:
        """Reduce a core value to its host representation.

        Parameters
        ----------
        value : Value
            The core value.
        environment : Mapping[Local, object]
            Values for its free locals.

        Returns
        -------
        object
            The host value.

        Raises
        ------
        MissingAttachmentError
            If an attachment reference names nothing.
        RuntimeTypeMismatch
            If an attachment's bound type disagrees with the reference, or a host value
            fails its validator.
        EvaluationError
            If a local is unbound, a primitive is unknown or fails on its
            arguments, or a projection meets a non-product value.
        """
        if isinstance(value, Var):
            try:
                held = environment[value.local]
            except KeyError as error:
                raise EvaluationError(
                    f"unbound QIEC local {value.local.name!r}"
                ) from error
            return self._determinate(held) if self._holes_live else held
        if isinstance(value, HoleValue):
            return self._determinate(self._closure(value, environment))
        if isinstance(value, LiteralValue):
            return self._literal(value)
        if isinstance(value, ConstructorValue):
            return self._constructor_value(value, environment)
        if isinstance(value, EvidenceValue):
            return value.evidence
        if isinstance(value, AttachmentRef):
            try:
                binding = self.attachments.values[value.attachment]
            except KeyError as error:
                raise MissingAttachmentError(
                    f"no host value is attached at {value.attachment}"
                ) from error
            if binding.type != value.type:
                raise RuntimeTypeMismatch(
                    f"attachment {value.attachment} has type {binding.type!r}, "
                    f"but the core reference expects {value.type!r}"
                )
            _validate(
                binding.value,
                binding.validator,
                value.type,
                f"attachment {value.attachment}",
            )
            return binding.value
        if isinstance(value, TransportValue):
            # The kernel has already checked the evidence.  Transport is erased
            # dynamically but remains explicit in serialized QIEC.
            return self._value(value.value, environment)
        if isinstance(value, ConditionalValue):
            condition = self._value(value.condition, environment)
            if isinstance(condition, torch.Tensor) and depends_on_position(condition):
                if condition.dtype != torch.bool or condition.dim() != 0:
                    raise EvaluationError("conditional value requires a scalar Boolean")
                if depends_on_enclosing(condition):
                    raise PositionDependentControl("a conditional value's condition")
                return self._selected(value, condition, environment)
            try:
                taken = decide(condition, "a conditional value's condition")
            except TypeError as error:
                raise EvaluationError(
                    "conditional value requires a scalar Boolean"
                ) from error
            return self._value(value.then if taken else value.otherwise, environment)
        if isinstance(value, PrimitiveApplication):
            implementation = IMPLEMENTATIONS.get(value.name)
            if implementation is None:
                raise EvaluationError(f"unknown QIEC primitive {value.name!r}")
            arguments = tuple(
                self._value(argument, environment) for argument in value.arguments
            )
            try:
                return implementation(self.numbers, *arguments)
            except (ArithmeticError, ValueError) as error:
                raise EvaluationError(
                    f"primitive {value.name!r} failed: {error}"
                ) from error
        if isinstance(value, TupleValue):
            return tuple(self._value(item, environment) for item in value.items)
        if isinstance(value, TensorValue):
            if not self.numbers.is_exact and not self._holes_live:
                sliced = dense_slice(value, environment)
                if sliced is not None:
                    return sliced
            return _stacked(
                [self._value(item, environment) for item in value.items],
                value.result_type,
                self.numbers,
            )
        if isinstance(value, Projection):
            source = self._value(value.value, environment)
            type_ = value.value.local.type if isinstance(value.value, Var) else None
            if isinstance(type_, TypeApplication) and not _product_application(type_):
                if (
                    not isinstance(source, RuntimeConstructor)
                    or type_.arguments
                    or source.result_type != type_
                    or source.static_arguments
                    or (record := self._record_layouts().get(type_.constructor)) is None
                    or source.constructor != record.id
                    or len(source.fields) != len(record.fields)
                    or not 0 <= value.position < len(record.fields)
                    or value.result_type != record.fields[value.position].type
                ):
                    raise EvaluationError("invalid nominal record projection")
                return source.fields[value.position]
            if not isinstance(source, tuple) or value.position >= len(source):
                raise EvaluationError(
                    f"projection {value.position} from a non-product runtime value"
                )
            return source[value.position]
        if isinstance(value, DistributionValue):
            if self._native_families and value.name in self._native_families:
                raise EvaluationError(
                    f"custom native family {value.name!r} requires its native executor; reference callbacks were not supplied"
                )
            declared = self._declared_families.get(value.name)
            record = family(value.name) if declared is None else declared.contract
            sampled = sampled_element(value.result_type)
            split = tensor_shape(sampled) if sampled is not None else None
            natural: tuple[int, ...] = ()
            if split is not None and record.event_rank > 0:
                natural = tuple(
                    _extent(PlateAxis(name="event", size=dimension))
                    for dimension in split[1][len(split[1]) - record.event_rank :]
                )
            arguments = {
                name: self._value(argument, environment)
                for name, argument in value.arguments
            }
            try:
                demand_parameters(
                    value.name,
                    ((item.name, item.constraint) for item in record.parameters),
                    record.conditions,
                    arguments,
                )
            except ParameterDomainError as error:
                error.site = _site_name(value.origin)
                raise EvaluationError(str(error)) from error
            if (
                record.carried_law is not None
                and sampled is not None
                and _holds_structured_values(sampled)
            ):
                # The checker admits only an unplated application over such a
                # law, which is a probability law, so the application is it.
                return arguments[record.carried_law]
            batch = tuple(
                _extent(axis)
                for axis in distribution_axes(value, families=self._family_registry)[0]
            )
            return RuntimeDistribution(
                backend=self.distributions
                if declared is None or self._module is None
                else DeclaredFamilyBackend(
                    self._module,
                    declared,
                    self._evaluate_member,
                    self.distributions,
                    tuple(
                        _literal_size(size, declared.name)
                        for size in value.static_arguments
                    ),
                ),
                numbers=self.numbers,
                family=value.name,
                arguments=arguments,
                batch=batch,
                event=tuple(_extent(axis) for axis in value.plate.event)[
                    : max(len(value.plate.event) - record.event_rank, 0)
                ],
                ranks={
                    parameter.name: parameter.rank for parameter in record.parameters
                },
                natural=natural,
            )
        if isinstance(value, BijectorValue):
            entry = self._bijectors.get(value.bijector)
            if entry is None:
                entry = bijector_entry(value.bijector)
            contract = entry.contract
            return HostBijector(
                name=value.bijector,
                entry=entry,
                arguments={
                    name: self._value(argument, environment)
                    for name, argument in value.arguments
                },
                ranks={
                    parameter.name: parameter.rank for parameter in contract.parameters
                },
                inverted=value.inverted,
            )
        if isinstance(value, LogMass):
            from quivers.qiec.relation_capped_path_law import CappedRelationPathLaw
            from quivers.qiec.relation_path_law import RelationPathLaw
            from quivers.qiec.structured_sampleables import FiniteSampleable

            sampleable = self._value(value.sampleable, environment)
            if not isinstance(
                sampleable,
                RuntimeDistribution
                | FiniteSampleable
                | RelationPathLaw
                | CappedRelationPathLaw,
            ):
                raise EvaluationError(
                    "log_mass was given a runtime value with no measure mass"
                )
            try:
                return sampleable.log_mass(batch_axes=len(value.batch))
            except (ArithmeticError, ValueError) as error:
                raise EvaluationError(f"log_mass failed: {error}") from error
        if isinstance(value, LogDensity):
            from quivers.qiec.relation_capped_path_law import CappedRelationPathLaw
            from quivers.qiec.relation_path_law import RelationPathLaw
            from quivers.qiec.structured_sampleables import FiniteSampleable

            sampleable = self._value(value.sampleable, environment)
            if not isinstance(
                sampleable,
                RuntimeDistribution
                | FiniteSampleable
                | RelationPathLaw
                | CappedRelationPathLaw,
            ):
                raise EvaluationError(
                    "log_prob was given a runtime value with no log density"
                )
            try:
                return sampleable.log_prob(
                    self._value(value.value, environment), bool(value.batch)
                )
            except (ArithmeticError, ValueError) as error:
                raise EvaluationError(f"log_prob failed: {error}") from error
        if isinstance(value, SiteValue):
            return value.label
        if isinstance(value, ParameterName):
            return value.spelled()
        if isinstance(value, Gather):
            return _gather(
                self._value(value.value, environment),
                self._value(value.index, environment),
            )
        if isinstance(value, WeightSum):
            return _tensor_operand(
                self._value(value.value, environment), "a weight sum"
            ).sum()
        if isinstance(value, SegmentSum):
            groups = _extent(PlateAxis(name="groups", size=value.groups))
            weights = _tensor_operand(
                self._value(value.value, environment), "a segment sum"
            )
            index = _tensor_operand(
                self._value(value.index, environment), "a segment sum"
            )
            if weights.dim() != 1 or index.shape != weights.shape:
                raise EvaluationError("segment sum takes two vectors of one length")
            _require_indices(index, groups, "segment sum")
            return weights.new_zeros(groups).index_add(0, index, weights)
        if isinstance(value, KernelMatrix):
            inputs = _tensor_operand(
                self._value(value.inputs, environment), "a kernel matrix"
            )
            if inputs.dim() != 1:
                raise EvaluationError("a kernel matrix takes a vector of inputs")
            length_scale = torch.as_tensor(
                self._value(value.length_scale, environment), dtype=inputs.dtype
            )
            amplitude = torch.as_tensor(
                self._value(value.amplitude, environment), dtype=inputs.dtype
            )
            if not bool((length_scale > 0).all()) or not bool((amplitude > 0).all()):
                raise EvaluationError(
                    "a kernel matrix needs a positive length scale and amplitude"
                )
            scaled = (inputs[:, None] - inputs[None, :]) / length_scale
            jitter = value.jitter * torch.eye(
                int(inputs.shape[0]), dtype=inputs.dtype, device=inputs.device
            )
            return amplitude * amplitude * torch.exp(-0.5 * scaled * scaled) + jitter
        if isinstance(value, AffineMap):
            return _affine(value, self._value, environment)
        if isinstance(value, TableMap):
            return _table(value, self._value, environment)
        if isinstance(value, DirectedTreeLogPartition):
            scores = _tensor_operand(
                self._value(value.scores, environment), "directed tree log scores"
            )
            root = self._value(value.root, environment)
            mask = _tensor_operand(
                self._value(value.mask, environment), "directed tree edge mask"
            )
            if not isinstance(root, int | torch.Tensor):
                raise EvaluationError("the root must be a scalar integer")
            try:
                return directed_tree_log_partition(scores, root, mask)
            except ValueError as error:
                raise EvaluationError(
                    f"directed_tree_log_partition failed: {error}"
                ) from error
        if isinstance(value, DppLogProb):
            features = _tensor_operand(
                self._value(value.features, environment), "dpp_log_prob features"
            )
            membership = _tensor_operand(
                self._value(value.membership, environment), "dpp_log_prob membership"
            )
            try:
                return dpp_log_prob(features, membership)
            except ValueError as error:
                raise EvaluationError(f"dpp_log_prob failed: {error}") from error
        if (
            isinstance(value, Reduction | Comprehension)
            and not self.numbers.is_exact
            and not self._holes_live
        ):
            contracted = dense_contraction(value, environment)
            if contracted is not None:
                return contracted
            if isinstance(value, Comprehension):
                sliced = dense_slice(value, environment)
                if sliced is not None:
                    return sliced
                row_gather = dense_row_gather_operands(value, environment)
                if row_gather is not None:
                    matrix, columns = row_gather
                    _require_indices(columns, matrix.shape[1], "gather")
                    return matrix.gather(1, columns.unsqueeze(1)).squeeze(1)
                gathered = dense_pointwise_gather(value, environment)
                if isinstance(gathered, int):
                    raise EvaluationError(f"gather index is outside {gathered} slices")
                if gathered is not None:
                    return gathered
                row_reduction = dense_axis_reduction(value)
                if row_reduction is not None:
                    operator, source, shape = row_reduction
                    try:
                        operand = dense_floating_tensor(
                            self._value(source, environment), shape
                        )
                        if operand is not None:
                            return _reduce(operator, operand, self.numbers, dim=-1)
                    except NotImplementedError:
                        pass
        if isinstance(value, Reduction):
            return _reduce(
                value.operator,
                _tensor_operand(self._value(value.value, environment), "a reduction"),
                self.numbers,
            )
        if isinstance(value, Rowwise):
            return _rowwise(
                value.operator,
                _tensor_operand(self._value(value.value, environment), value.operator),
            )
        if isinstance(value, TensorKernel):
            kernel = kernel_spec(value.kernel)
            if kernel.identity:
                # The checked axis changes type only. Keep the representation
                # of its entries, including tuples of records.
                return self._determinate(self._value(value.arguments[0], environment))
            return _kernel_value(
                value,
                tuple(
                    self._kernel_operand(
                        value.kernel,
                        spec.kind,
                        argument,
                        environment,
                        capture_all_tensors=spec.capture_all_tensors,
                    )
                    for spec, argument in zip(
                        kernel.operands,
                        value.arguments,
                        strict=False,
                    )
                ),
                self.numbers,
            )
        if isinstance(value, Comprehension):
            return self._tabulated(value, environment)
        if isinstance(value, IndexFold | IndexScan):
            extent = _extent(PlateAxis(name="fold", size=value.extent))
            state, index = value.binders
            current = self._value(value.initial, environment)
            states: list[object] = []
            for position in range(extent):
                current = self._value(
                    value.body,
                    Scope.of(environment)
                    .bind(state, current)
                    .bind(index, self.numbers.number("integer", position)),
                )
                if isinstance(value, IndexScan):
                    states.append(current)
            if isinstance(value, IndexScan):
                return _stacked(states, value.result_type, self.numbers)
            return current
        if isinstance(value, LetValue):
            scope = Scope.of(environment)
            for binding in value.bindings:
                scope = scope.bind(binding.binder, self._value(binding.value, scope))
            return self._value(value.body, scope)
        if isinstance(value, RecordValue):
            return RuntimeRecord(
                labels=tuple(field.label for field in value.fields),
                values=tuple(
                    self._value(field.value, environment) for field in value.fields
                ),
            )
        if isinstance(value, FieldProjection):
            return self._record(value.record, environment).field(value.label)
        if isinstance(value, RecordRestriction):
            record = self._record(value.record, environment)
            labels = _row_labels(value.result_type)
            return RuntimeRecord(
                labels=labels, values=tuple(record.field(label) for label in labels)
            )
        if isinstance(value, RecordDefaults):
            record = self._record(value.record, environment)
            defaults = self._record(value.defaults, environment)
            present = set(record.labels)
            labels = _row_labels(value.result_type)
            return RuntimeRecord(
                labels=labels,
                values=tuple(
                    record.field(label) if label in present else defaults.field(label)
                    for label in labels
                ),
            )
        if isinstance(value, RecordConcat):
            left = self._record(value.left, environment)
            right = self._record(value.right, environment)
            joined = dict(zip(left.labels, left.values, strict=True))
            joined.update(zip(right.labels, right.values, strict=True))
            labels = tuple(sorted(joined))
            return RuntimeRecord(
                labels=labels, values=tuple(joined[label] for label in labels)
            )
        if isinstance(value, VariantInjection):
            return RuntimeVariant(
                label=value.label, payload=self._value(value.payload, environment)
            )
        if isinstance(value, SumInjection):
            return RuntimeInjection(
                position=value.position,
                payload=self._value(value.payload, environment),
            )
        if isinstance(value, VariantEmbed):
            return self._variant(value.variant, environment)
        if isinstance(value, Lambda):
            return RuntimeClosure(function=value, environment=environment)
        if isinstance(value, Ordinal):
            return self._ordinal(value, environment)
        if isinstance(value, FromOrdinal):
            return self._from_ordinal(value, environment)
        if isinstance(value, StaticElement):
            element = static_element(value.index)
            if isinstance(element, StaticElement):
                raise EvaluationError(
                    "a static term read as a value is evaluated only once its "
                    "computation's static arguments are given, and "
                    f"{value.index!r} is open"
                )
            return self._value(element, environment)
        raise TypeError(f"unsupported QIEC value {type(value).__name__}")

    def _finite_declarations(self, axis: TypeExpr) -> KernelRegistry:
        """The declarations that order a finite type no axis erases.

        Parameters
        ----------
        axis : TypeExpr
            A finite type that is not ``Fin e``.

        Returns
        -------
        KernelRegistry
            The run's declarations.

        Raises
        ------
        EvaluationError
            If no program is running, so no declarations order the type, or
            the type reaches an abstract family, whose elements' positions
            are fixed only where it is realized.
        """
        registry = self._registry
        if registry is None:
            raise EvaluationError(
                f"the positions of {render_axis(axis)} are read from the "
                "declarations of a running program"
            )
        if abstract_alphabets(axis, registry):
            raise EvaluationError(
                f"the position of an element of {render_axis(axis)} is "
                "fixed only where its type is realized"
            )
        return registry

    def _ordinal(self, value: Ordinal, environment: Mapping[Local, object]) -> object:
        """The position of an element of a finite type, entrywise on a tensor.

        Parameters
        ----------
        value : Ordinal
            The term.
        environment : Mapping[Local, object]
            The bindings in scope.

        Returns
        -------
        object
            The ``Int`` position, or the tensor of positions: an element of
            ``Fin e`` is held as its position already.

        Raises
        ------
        EvaluationError
            If the type's positions are fixed only where it is realized, or
            no program's declarations order it.
        """
        held = self._value(value.value, environment)
        if fin_extent(value.axis) is not None:
            return held
        registry = self._finite_declarations(value.axis)
        if value.axis == BOOL and isinstance(held, torch.Tensor):
            return held.to(self.numbers.dtype("integer"))
        shape = tensor_shape(value.result_type)
        rank = 0 if shape is None else len(shape[1])

        def position(entry: object, depth: int) -> object:
            """The positions of the elements one held entry has.

            Parameters
            ----------
            entry : object
                An element, or a tuple of entries.
            depth : int
                The axes the entry still has.

            Returns
            -------
            object
                The element's position, or the entries' positions stacked.

            Raises
            ------
            EvaluationError
                If an entry with axes is not a tuple.
            """
            if depth == 0:
                tree = element_tree(value.axis, entry, registry)
                return self.numbers.number(
                    "integer", element_ordinal(value.axis, tree, registry)
                )
            if not isinstance(entry, tuple):
                raise EvaluationError(
                    f"a tensor of {render_axis(value.axis)} is not held as its entries"
                )
            return _stacked(
                [position(item, depth - 1) for item in entry],
                value.result_type,
                self.numbers,
            )

        return position(held, rank)

    def _from_ordinal(
        self, value: FromOrdinal, environment: Mapping[Local, object]
    ) -> object:
        """The element of a finite type at a position, entrywise on a tensor.

        Parameters
        ----------
        value : FromOrdinal
            The projection.
        environment : Mapping[Local, object]
            The bindings in scope.

        Returns
        -------
        object
            The element: for ``Fin e`` the position itself, its run-time
            form; for any other finite type the element its order puts
            there, and the tensor of elements as nested entries.

        Raises
        ------
        EvaluationError
            If the position is not an ``Int`` or is outside ``0`` to
            ``|T| - 1``, or the type's elements are fixed only where it is
            realized or have no value form.
        """
        shape = tensor_shape(value.result_type)
        element = value.result_type if shape is None else shape[0]
        extent = fin_extent(element)
        registry: KernelRegistry | None = None
        if extent is not None:
            size = _extent(PlateAxis(name="position", size=extent))
        else:
            registry = self._finite_declarations(element)
            size = axis_cardinality(element, registry)
        position = self._value(value.value, environment)
        selector = _tensor_operand(position, "position")
        if selector.dtype.is_floating_point or selector.dtype == torch.bool:
            raise EvaluationError(
                f"a position projected onto {render_axis(element)} is not an Int"
            )
        demand(
            (selector >= 0) & (selector < size),
            lambda: EvaluationError(
                f"a position is outside {render_axis(element)}, whose "
                f"positions are 0 to {size - 1}"
            ),
        )
        if registry is None:
            return position
        if element == BOOL:
            # Booleans have a tensor representation even under a mapped
            # index, where a host read of the selector is unavailable.
            return selector.to(torch.bool)

        def decode(entry: object) -> object:
            """The elements at the positions one list entry has.

            Parameters
            ----------
            entry : object
                A position, or a list of entries.

            Returns
            -------
            object
                The element, or a tuple of the entries' elements.

            Raises
            ------
            AssertionError
                If a position is not an integer.
            """
            if isinstance(entry, list):
                return tuple(decode(item) for item in entry)
            assert isinstance(entry, int), "a position tensor holds integers"
            return held_element(
                element, element_at(element, entry, registry), registry, self.numbers
            )

        return decode(selector.tolist())

    def _record(
        self, value: Value, environment: Mapping[Local, object]
    ) -> RuntimeRecord:
        """Reduce a value that must be a record.

        Parameters
        ----------
        value : Value
            The core value.
        environment : Mapping[Local, object]
            Values for its free locals.

        Returns
        -------
        RuntimeRecord
            The record.

        Raises
        ------
        EvaluationError
            If the value is not a record.
        """
        reduced = self._value(value, environment)
        if not isinstance(reduced, RuntimeRecord):
            raise EvaluationError("a record operation met a value that is not a record")
        return reduced

    def _variant(
        self, value: Value, environment: Mapping[Local, object]
    ) -> RuntimeVariant:
        """Reduce a value that must be a variant.

        Parameters
        ----------
        value : Value
            The core value.
        environment : Mapping[Local, object]
            Values for its free locals.

        Returns
        -------
        RuntimeVariant
            The variant.

        Raises
        ------
        EvaluationError
            If the value is not a variant.
        """
        reduced = self._value(value, environment)
        if not isinstance(reduced, RuntimeVariant):
            raise EvaluationError(
                "a variant operation met a value that is not a variant"
            )
        return reduced

    def _constructor_value(
        self,
        value: ConstructorValue,
        environment: Mapping[Local, object],
        *,
        lazy: bool = False,
    ) -> RuntimeConstructor:
        """Materialize a constructor tree in its ordinary field order.

        Parameters
        ----------
        value
            The checked constructor occurrence.
        environment
            The local bindings shared by its field values.
        lazy
            Whether a field may hold a hole closure rather than a value;
            only a binding position builds its value lazily.

        Returns
        -------
        RuntimeConstructor
            The materialized value, with one node per constructor occurrence.
        """
        frames: list[tuple[ConstructorValue, Iterator[Value], list[HeldValue]]] = [
            (value, iter(value.fields), [])
        ]
        while True:
            constructor, pending, fields = frames[-1]
            try:
                field = next(pending)
            except StopIteration:
                result = RuntimeConstructor(
                    constructor=constructor.constructor,
                    static_arguments=constructor.static_arguments,
                    fields=tuple(fields),
                    result_type=constructor.result_type,
                )
                frames.pop()
                if not frames:
                    return result
                frames[-1][2].append(result)
                continue
            if isinstance(field, ConstructorValue):
                frames.append((field, iter(field.fields), []))
            elif lazy:
                fields.append(self._held(field, environment))
            else:
                fields.append(self._value(field, environment))

    def _arm_holes(self, term: QiecModel) -> None:
        """Turn on hole tracking when the run can meet a hole.

        Parameters
        ----------
        term : QiecModel
            The computation or value about to run.
        """
        self._holes_live = (
            self._holes_live
            or bool(self._fills)
            or _contains_holes(self._module)
            or _contains_holes(term)
        )

    def _closure(
        self, hole: HoleValue, environment: Mapping[Local, HeldValue]
    ) -> HoleClosure:
        """Close a hole over the bindings in scope where it is reached.

        Parameters
        ----------
        hole : HoleValue
            The hole.
        environment : Mapping[Local, HeldValue]
            The bindings in scope.

        Returns
        -------
        HoleClosure
            The hole and its bindings.
        """
        self._holes_live = True
        return HoleClosure(
            hole=hole,
            environment=cast(Mapping[Local, HeldValue], environment),
        )

    def _resolve(self, closure: HoleClosure) -> HeldValue:
        """The value of a filled hole, evaluated once per closure.

        Parameters
        ----------
        closure : HoleClosure
            The hole and its bindings.

        Returns
        -------
        HeldValue
            The filling, evaluated under the closure's bindings; it may
            itself hold closures of holes the filling contains.

        Raises
        ------
        _HoleNeeded
            If the hole has no filling.
        """
        known = self._filled.get(id(closure))
        if known is not None:
            return known[1]
        filling = self._fills.get(closure.hole.name)
        if filling is None:
            raise _HoleNeeded(closure)
        value = self._held(filling, Scope.of(closure.environment))
        self._filled[id(closure)] = (closure, value)
        return value

    def _kernel_operand(
        self,
        kernel: str,
        kind: str,
        argument: Value,
        environment: Mapping[Local, object],
        *,
        capture_all_tensors: bool = False,
    ) -> KernelOperand:
        """Evaluate one operand of a tensor kernel as its declaration reads it.

        Parameters
        ----------
        kernel : str
            The kernel, for diagnostics.
        kind : str
            The operand's kind: ``"tensor"``, ``"function"`` or
            ``"structure"``.
        argument : Value
            The operand.
        environment : Mapping[Local, object]
            Values in scope.
        capture_all_tensors : bool
            Include nonfloating tensor captures when preparing a function.

        Returns
        -------
        KernelOperand
            A tensor, a function the implementation can call, or a
            first-order value.

        Raises
        ------
        EvaluationError
            If the value is not of the operand's kind.
        """
        held = self._determinate(self._value(argument, environment))
        if kind == "function":
            if not isinstance(held, RuntimeClosure):
                raise EvaluationError(f"{kernel} takes a function value here")
            return machine_function(self, held, all_tensors=capture_all_tensors)
        if kind == "structure":
            if not isinstance(held, torch.Tensor | tuple | RuntimeRecord):
                raise EvaluationError(
                    f"{kernel} takes a tensor, or a record or product of tensors, here"
                )
            return held
        return _tensor_operand(held, kernel)

    def _head(self, held: HeldValue) -> HeldValue:
        """Resolve filled holes at the head of a value.

        Parameters
        ----------
        held : HeldValue
            A value as the machine holds it.

        Returns
        -------
        HeldValue
            The value with its outermost hole closures replaced by their
            fillings; its parts may still hold closures.

        Raises
        ------
        _HoleNeeded
            If the head is a hole with no filling.
        """
        while isinstance(held, HoleClosure):
            held = self._resolve(held)
        return held

    def _determinate(self, held: HeldValue) -> HeldValue:
        """Resolve every hole a value holds, as an inspecting step needs.

        Parameters
        ----------
        held : HeldValue
            A value as the machine holds it.

        Returns
        -------
        HeldValue
            The value with every hole closure in it, at any depth of
            tuples, constructors, records, and variants, replaced by its
            filling. A function's captured bindings are not inspected:
            they are needed only when it is applied.

        Raises
        ------
        _HoleNeeded
            If some hole it holds has no filling.
        """
        held = self._head(held)
        if isinstance(held, tuple):
            items = tuple(self._determinate(item) for item in held)
            return held if all(a is b for a, b in zip(items, held)) else items
        if isinstance(held, RuntimeConstructor):
            fields = tuple(self._determinate(item) for item in held.fields)
            if all(a is b for a, b in zip(fields, held.fields)):
                return held
            return held.with_(fields=fields)
        if isinstance(held, RuntimeRecord):
            values = tuple(self._determinate(item) for item in held.values)
            if all(a is b for a, b in zip(values, held.values)):
                return held
            return held.with_(values=values)
        if isinstance(held, RuntimeVariant | RuntimeInjection):
            payload = self._determinate(held.payload)
            return held if payload is held.payload else held.with_(payload=payload)
        return held

    def _settle(self, held: HeldValue, open_holes: list[HoleClosure]) -> HeldValue:
        """Resolve every filled hole of a result, collecting the open ones.

        Parameters
        ----------
        held : HeldValue
            A result as the machine holds it.
        open_holes : list[HoleClosure]
            Receives each closure of a hole with no filling.

        Returns
        -------
        HeldValue
            The result with filled holes replaced by their fillings and the
            closures of open holes left in place.
        """
        while isinstance(held, HoleClosure):
            if held.hole.name not in self._fills and id(held) not in self._filled:
                open_holes.append(held)
                return held
            held = self._resolve(held)
        if isinstance(held, tuple):
            return tuple(self._settle(item, open_holes) for item in held)
        if isinstance(held, RuntimeConstructor):
            return held.with_(
                fields=tuple(self._settle(item, open_holes) for item in held.fields)
            )
        if isinstance(held, RuntimeRecord):
            return held.with_(
                values=tuple(self._settle(item, open_holes) for item in held.values)
            )
        if isinstance(held, RuntimeVariant | RuntimeInjection):
            return held.with_(payload=self._settle(held.payload, open_holes))
        return held

    def _finish(self, result: HeldValue) -> HeldValue:
        """The outcome of a top-level run: a value or an indeterminate result.

        Parameters
        ----------
        result : HeldValue
            What the machine returned.

        Returns
        -------
        HeldValue
            The value itself when it holds no open hole; otherwise an
            `Indeterminate` carrying the partial value and every open
            closure, or the suspension the machine returned.
        """
        if isinstance(result, Indeterminate) or not self._holes_live:
            return result
        open_holes: list[HoleClosure] = []
        settled = self._settle(cast(HeldValue, result), open_holes)
        if not open_holes:
            return settled
        return Indeterminate(value=settled, closures=tuple(open_holes))

    def _tabulated(
        self, value: Comprehension, environment: Mapping[Local, HeldValue]
    ) -> object:
        """A tensor comprehension, its body evaluated once over every index.

        The comprehension and those directly nested in its body are one
        table over the product of their index ranges (`_table`). The
        reference machine evaluates the body an index at a time where it
        computes in host numbers: over exact numbers, for a comprehension
        that builds laws under the reference backend, which reads a law's
        arguments as host numbers, and for a comprehension that holds a
        typed hole, whose every entry is a suspension of its own. A table
        whose entries are host values (`_tabulable`) is a tuple of them,
        built an index at a time as well.

        Parameters
        ----------
        value : Comprehension
            The comprehension.
        environment : Mapping[Local, HeldValue]
            The values in scope.

        Returns
        -------
        object
            The table: a tensor when its entries are numbers, nested
            tuples of its entries otherwise.

        Raises
        ------
        KernelFailure
            With code ``tabulation:host-control`` when the body reads a
            value that varies with the index as a host value, a choice
            among host values or a count, which no table holds.
        """
        if (
            self.numbers.is_exact
            or _contains_holes(value)
            or (not self.distributions.differentiable and builds_distributions(value))
            or not _tabulable(
                _element_type(value.result_type),
                self._record_layouts(),
                laws=self.distributions.differentiable,
            )
            or _gathers_host_entries(
                value, self._record_layouts(), laws=self.distributions.differentiable
            )
        ):
            return self._entrywise(value, environment)
        axes, body = comprehension_axes(value)
        enclosed = evaluating()
        try:
            return self._table(
                tuple(axis.binder for axis in axes),
                tuple(_comprehension_extent(axis) for axis in axes),
                body,
                value.result_type,
                (),
                environment,
            )
        except PositionDependentControl as error:
            if enclosed:
                raise
            raise KernelFailure(
                "tabulation:host-control",
                f"{error} varies with the index of a comprehension and is read as "
                "a host value, which no table of entries holds",
            ) from error

    def _entrywise(
        self, value: Comprehension, environment: Mapping[Local, HeldValue]
    ) -> object:
        """A comprehension evaluated an index at a time, on the reference machine.

        Parameters
        ----------
        value : Comprehension
            The comprehension.
        environment : Mapping[Local, HeldValue]
            The values in scope.

        Returns
        -------
        object
            The table.
        """
        return _stacked(
            [
                self._value(
                    value.body,
                    Scope.of(environment).bind(
                        value.binder, self.numbers.number("integer", index)
                    ),
                )
                for index in range(_comprehension_extent(value))
            ],
            value.result_type,
            self.numbers,
        )

    def _table(
        self,
        indices: tuple[Local, ...],
        extents: tuple[int, ...],
        body: Value,
        result_type: TypeExpr,
        leading: tuple[int, ...],
        environment: Mapping[Local, HeldValue],
    ) -> object:
        """The table of a body over the product of index ranges.

        The comprehensions of the body that are tables of their own are
        evaluated first (`hoist_tables`). A body that selects between two
        values is evaluated once over the flattened product of the ranges,
        where a selection by the index takes each arm at the indices that
        take it (`_product_table`); every other body is mapped over one
        range at a time, the selections of tensors by the indices read as
        views (`_axis_table`).

        Parameters
        ----------
        indices : tuple[Local, ...]
            The indices, outermost first.
        extents : tuple[int, ...]
            Their extents.
        body : Value
            The entry at each index.
        result_type : TypeExpr
            The type of the table without its ``leading`` axes.
        leading : tuple[int, ...]
            The extents of the leading indices ``result_type`` omits.
        environment : Mapping[Local, HeldValue]
            The values in scope.

        Returns
        -------
        object
            The table.

        Raises
        ------
        EvaluationError
            If the table is empty and its numeric shape is not static.
        """
        if 0 in extents:
            kind = number_kind(result_type)
            if kind is None:
                return _empty_table(extents)
            shape = static_shape(result_type)
            if shape is None:
                raise EvaluationError("an empty tensor needs a literal shape")
            return self.numbers.zeros((*leading, *shape), kind)
        scope = Scope.of(environment)
        body, tables = hoist_tables(body, indices, scope.__contains__)
        extent_of = dict(zip(indices, extents, strict=True))
        for hoisted in tables:
            axes, inner = comprehension_axes(hoisted.table)
            outer = tuple(extent_of[index] for index in hoisted.indices)
            scope = scope.bind(
                hoisted.local,
                self._table(
                    (*hoisted.indices, *(axis.binder for axis in axes)),
                    (*outer, *(_comprehension_extent(axis) for axis in axes)),
                    inner,
                    hoisted.table.result_type,
                    outer,
                    scope,
                ),
            )
        if has_conditional(body):
            leaves, layout = self._product_table(indices, extents, body, scope)
        else:
            leaves, layout = self._axis_table(indices, extents, body, scope)
        return _unpacked_table(leaves, layout, extents)

    def _index_range(self, extent: int) -> torch.Tensor:
        """The indices of a range, as the machine holds integers.

        Parameters
        ----------
        extent : int
            The range's extent.

        Returns
        -------
        torch.Tensor
            ``0, 1, ..., extent - 1``.
        """
        return torch.arange(
            extent,
            dtype=self.numbers.dtype("integer"),
            device=self.numbers.torch_device,
        )

    def _product_table(
        self,
        indices: tuple[Local, ...],
        extents: tuple[int, ...],
        body: Value,
        scope: Scope[Local, HeldValue],
    ) -> tuple[tuple[torch.Tensor, ...], _EntryLayout]:
        """A body mapped once over the flattened product of index ranges.

        Parameters
        ----------
        indices : tuple[Local, ...]
            The indices, outermost first.
        extents : tuple[int, ...]
            Their extents.
        body : Value
            The entry at each index.
        scope : Scope[Local, HeldValue]
            The values in scope.

        Returns
        -------
        tuple[tuple[torch.Tensor, ...], _EntryLayout]
            The tensors of the entries, the index axes leading each, and
            how they make an entry.
        """
        grid = torch.cartesian_prod(
            *(self._index_range(extent) for extent in extents)
        ).reshape(-1, len(extents))
        layouts: list[_EntryLayout] = []

        def entry(position: torch.Tensor) -> tuple[torch.Tensor, ...]:
            """The tensors of the entry at one index tuple.

            Parameters
            ----------
            position : torch.Tensor
                One index per range, outermost first.

            Returns
            -------
            tuple[torch.Tensor, ...]
                The entry's tensors.
            """
            bound = scope
            for column, index in enumerate(indices):
                bound = bound.bind(index, position[column])
            leaves, layout = _packed_entry(self._value(body, bound))
            layouts.append(layout)
            return leaves

        values, accepted = map_position_values(entry, grid)
        reject_unless(accepted.all(), _refused_entry)
        return (
            tuple(leaf.reshape(*extents, *leaf.shape[1:]) for leaf in values),
            layouts[0],
        )

    def _axis_table(
        self,
        indices: tuple[Local, ...],
        extents: tuple[int, ...],
        body: Value,
        scope: Scope[Local, HeldValue],
    ) -> tuple[tuple[torch.Tensor, ...], _EntryLayout]:
        """A body evaluated along the independent index ranges.

        Each range is one mapping level, the next nested in it. A tensor
        the body selects by indices (`slice_selections`) is mapped along
        the axes they select, at their levels, so the selection is a view
        of it and the entries are the only tensor the table allocates.
        Pointwise arithmetic and direct reductions can act on these views
        across the whole table.

        Parameters
        ----------
        indices : tuple[Local, ...]
            The indices, outermost first.
        extents : tuple[int, ...]
            Their extents.
        body : Value
            The entry at each index.
        scope : Scope[Local, HeldValue]
            The values in scope.

        Returns
        -------
        tuple[tuple[torch.Tensor, ...], _EntryLayout]
            The tensors of the entries, the index axes leading each, and
            how they make an entry.

        Raises
        ------
        EvaluationError
            If a selected tensor has fewer slices along an axis than the
            index selecting it has values.
        """
        body, selections = slice_selections(body, indices, scope.__contains__)
        extent_of = dict(zip(indices, extents, strict=True))
        sources: list[torch.Tensor] = []
        for selection in selections:
            source = _tensor_operand(
                self._value(selection.source, scope), "a selection"
            )
            if source.dim() < len(selection.indices):
                raise EvaluationError("gather selects from a scalar")
            for axis, index in enumerate(selection.indices):
                slices = int(source.shape[axis])
                if extent_of[index] > slices:
                    raise EvaluationError(f"gather index is outside {slices} slices")
            sources.append(source)
        result: torch.Tensor | None = None
        if isinstance(
            body, PrimitiveApplication | LiteralValue | Var
        ) and total_pointwise_scalar(body, frozenset(indices)):
            inputs = reads(body)
            for axis, (index, extent) in enumerate(zip(indices, extents, strict=True)):
                if index in inputs:
                    shape = tuple(
                        extent if i == axis else 1 for i in range(len(indices))
                    )
                    scope = scope.bind(index, self._index_range(extent).reshape(shape))
            for selection, source in zip(selections, sources, strict=True):
                aligned = _broadcast_selection(selection, source, indices, extents)
                scope = scope.bind(selection.local, aligned)
            result = _tensor_operand(self._value(body, scope), "a table")
        elif (
            isinstance(body, Reduction)
            and body.operator != "projective_tree_partition"
            and isinstance(body.value, Var)
            and len(selections) == 1
            and body.value.local == selections[0].local
            and sources[0].ndim > len(selections[0].indices)
        ):
            aligned = _broadcast_selection(selections[0], sources[0], indices, extents)
            rows = (
                aligned
                if aligned.ndim == len(indices) + 1
                else aligned.flatten(start_dim=len(indices))
            )
            result = _reduce(body.operator, rows, self.numbers, dim=-1)
        if result is not None:
            table = result if tuple(result.shape) == extents else result.expand(extents)
            return _packed_entry(table)
        layouts: list[_EntryLayout] = []

        def level(
            depth: int,
            bound: Scope[Local, HeldValue],
            held: tuple[torch.Tensor, ...],
            remaining: tuple[tuple[Local, ...], ...],
        ) -> tuple[torch.Tensor, ...]:
            """The tensors of the entries below one mapping level.

            Parameters
            ----------
            depth : int
                The number of indices already bound.
            bound : Scope[Local, HeldValue]
                The values in scope, those indices included.
            held : tuple[torch.Tensor, ...]
                Each selection's tensor, mapped along the indices bound.
            remaining : tuple[tuple[Local, ...], ...]
                Each selection's indices not yet bound, in order.

            Returns
            -------
            tuple[torch.Tensor, ...]
                The tensors, an axis for each index not yet bound leading.
            """
            if depth == len(indices):
                for selection, tensor in zip(selections, held, strict=True):
                    bound = bound.bind(selection.local, tensor)
                leaves, layout = _packed_entry(self._value(body, bound))
                layouts.append(layout)
                return leaves
            index = indices[depth]
            extent = extents[depth]
            mapped = tuple(
                position for position, rest in enumerate(remaining) if index in rest
            )
            along = tuple(
                held[position]
                .movedim(remaining[position].index(index), 0)
                .narrow(0, 0, extent)
                for position in mapped
            )
            rest = tuple(
                tuple(other for other in own if other != index) for own in remaining
            )

            def at(
                position: tuple[torch.Tensor, tuple[torch.Tensor, ...]],
            ) -> tuple[torch.Tensor, ...]:
                """The tensors of the entries at one index of this level.

                Parameters
                ----------
                position : tuple[torch.Tensor, tuple[torch.Tensor, ...]]
                    The index, and the slice of each selection it maps.

                Returns
                -------
                tuple[torch.Tensor, ...]
                    The tensors below it.
                """
                number, slices = position
                inner = list(held)
                for slot, tensor in zip(mapped, slices, strict=True):
                    inner[slot] = tensor
                return level(depth + 1, bound.bind(index, number), tuple(inner), rest)

            values, accepted = map_position_values(
                at, (self._index_range(extent), along)
            )
            reject_unless(accepted.all(), _refused_entry)
            return values

        leaves = level(
            0,
            scope,
            tuple(sources),
            tuple(selection.indices for selection in selections),
        )
        return leaves, layouts[0]

    def _selected(
        self,
        value: ConditionalValue,
        condition: torch.Tensor,
        environment: Mapping[Local, HeldValue],
    ) -> object:
        """A conditional value whose condition varies with the position.

        Each arm is evaluated at the positions that take it
        (`quivers._positions.branch`), so an arm is never evaluated, and
        never checks or refuses, where it is not taken.

        Parameters
        ----------
        value : ConditionalValue
            The conditional value.
        condition : torch.Tensor
            Its condition, a scalar Boolean at each position.
        environment : Mapping[Local, HeldValue]
            The values in scope.

        Returns
        -------
        object
            The arm's value at each position.

        Raises
        ------
        EvaluationError
            If the arms give values of different structure.
        """
        scope = Scope.of(environment)
        free = sorted(
            (
                local
                for local in reads(value.then) | reads(value.otherwise)
                if local in scope
            ),
            key=lambda local: local.name,
        )
        carried: list[tuple[torch.Tensor, ...]] = []
        carried_layouts: list[_EntryLayout | None] = []
        for local in free:
            packed = _packable_entry(scope[local])
            carried.append(packed[0] if packed is not None else ())
            carried_layouts.append(packed[1] if packed is not None else None)
        layouts: list[_EntryLayout] = []

        def arm(
            term: Value,
        ) -> Callable[[list[tuple[torch.Tensor, ...]]], tuple[torch.Tensor, ...]]:
            """One arm, as a function of the values it reads.

            Parameters
            ----------
            term : Value
                The arm.

            Returns
            -------
            Callable
                The arm's tensors at one position, from the tensors of
                the values it reads there.
            """

            def run(values: list[tuple[torch.Tensor, ...]]) -> tuple[torch.Tensor, ...]:
                """The arm at one position.

                Parameters
                ----------
                values : list[tuple[torch.Tensor, ...]]
                    The tensors of each value the arms read.

                Returns
                -------
                tuple[torch.Tensor, ...]
                    The arm's tensors.
                """
                bound = scope
                for local, own, layout in zip(
                    free, values, carried_layouts, strict=True
                ):
                    if layout is not None:
                        bound = bound.bind(local, _entry_of(layout, iter(own)))
                leaves, result = _packed_entry(self._value(term, bound))
                layouts.append(result)
                return leaves

            return run

        leaves = branch(condition, arm(value.then), arm(value.otherwise), carried)
        if any(layout != layouts[0] for layout in layouts):
            raise EvaluationError(
                "the arms of a conditional value give values of different structure"
            )
        return _entry_of(layouts[0], iter(leaves))

    def _held(self, value: Value, environment: Mapping[Local, HeldValue]) -> HeldValue:
        """Evaluate a value for a position that binds it without inspecting it.

        A binding, a field, an argument, and a result hold whatever they are
        given, so a hole there becomes its closure and the run goes on. Any
        other value form is evaluated as an inspecting step would.

        Parameters
        ----------
        value : Value
            The core value.
        environment : Mapping[Local, HeldValue]
            Values for its free locals.

        Returns
        -------
        HeldValue
            The value, possibly holding hole closures.

        Raises
        ------
        EvaluationError
            If a variable has no binding in the environment.
        """
        if isinstance(value, HoleValue):
            return self._closure(value, environment)
        if isinstance(value, Var):
            try:
                return cast(HeldValue, environment[value.local])
            except KeyError as error:
                raise EvaluationError(
                    f"unbound QIEC local {value.local.name!r}"
                ) from error
        if not self._holes_live:
            return cast(HeldValue, self._value(value, environment))
        if isinstance(value, TupleValue):
            return tuple(self._held(item, environment) for item in value.items)
        if isinstance(value, ConstructorValue):
            return self._constructor_value(value, environment, lazy=True)
        if isinstance(value, RecordValue):
            return RuntimeRecord(
                labels=tuple(field.label for field in value.fields),
                values=tuple(
                    self._held(field.value, environment) for field in value.fields
                ),
            )
        if isinstance(value, VariantInjection):
            return RuntimeVariant(
                label=value.label, payload=self._held(value.payload, environment)
            )
        if isinstance(value, SumInjection):
            return RuntimeInjection(
                position=value.position,
                payload=self._held(value.payload, environment),
            )
        if isinstance(value, TransportValue):
            return self._held(value.value, environment)
        if isinstance(value, LetValue):
            scope = Scope.of(environment)
            for binding in value.bindings:
                scope = scope.bind(binding.binder, self._held(binding.value, scope))
            return self._held(value.body, scope)
        return cast(HeldValue, self._value(value, environment))

    def _inspected(
        self,
        current: Computation | _Returned,
        env: Mapping[Local, HeldValue],
        stack: Sequence[_Frame],
    ) -> None:
        """Force every operand the next step inspects, and nothing else.

        The machine calls this before a step whenever the run can meet a
        hole. A step whose operand needs an open hole is where the run
        suspends; because this runs before the step does anything, the
        suspended state is exactly the state before the step, and resuming
        it after a filling replays the step.

        Parameters
        ----------
        current : Computation or _Returned
            The step about to run.
        env : Mapping[Local, HeldValue]
            The bindings in scope.
        stack : Sequence[_Frame]
            The frame stack; a value returning into a frame that validates
            it or hands it to host code is inspected.

        Raises
        ------
        _HoleNeeded
            If an inspected operand needs a hole with no filling.
        """
        if isinstance(current, _Returned):
            if stack and not isinstance(
                stack[-1],
                _BindFrame
                | _PathFrame
                | _PureFrame
                | _CallFrame
                | _RestoredTraceAddresses
                | _MaskFrame
                | _InstanceFrame,
            ):
                self._determinate(cast(HeldValue, current.value))
            return
        operands: tuple[Value, ...] = ()
        held: tuple[Value, ...] = ()
        if isinstance(current, Return):
            held = (current.value,)
        elif isinstance(current, Call | ApplyPure):
            held = current.arguments
        elif isinstance(current, If):
            operands = (current.condition,)
        elif isinstance(current, Case):
            self._head(self._held(current.scrutinee, env))
        elif isinstance(current, Apply):
            self._head(self._held(current.function, env))
            held = (current.argument,)
        elif isinstance(current, VariantCase | VariantSplit | SumCase):
            operands = (current.scrutinee,)
        elif isinstance(current, Handle):
            operands = current.arguments
        elif isinstance(current, Perform):
            operands = current.request.arguments
        elif isinstance(current, Resume):
            operands = (current.value, *current.arguments)
        elif isinstance(current, CallAddress):
            operands = () if current.previous is None else (current.previous,)
        elif isinstance(current, WithTraceAddresses):
            operands = (
                *current.addresses,
                *(() if current.previous is None else (current.previous,)),
            )
        for operand in operands:
            self._value(operand, env)
        # A held position keeps a hole as its closure, but an operation
        # inside it (``x + ?h``) still inspects its operands.
        for operand in held:
            self._held(operand, env)

    def _suspend(
        self,
        closure: HoleClosure,
        current: Computation | _Returned,
        env: Scope[Local, HeldValue],
        stack: list[_Frame],
        resumption_path: tuple[int, ...],
    ) -> Indeterminate:
        """Stop a run at a step that needs an open hole.

        Parameters
        ----------
        closure : HoleClosure
            The hole the step needs.
        current : Computation or _Returned
            The step, not yet run.
        env : Scope[Local, HeldValue]
            The bindings in scope.
        stack : list[_Frame]
            The frame stack, kept live for the resumption.
        resumption_path : tuple[int, ...]
            The resumption address in force.

        Returns
        -------
        Indeterminate
            The indeterminate result, carrying the suspension that
            `resume` continues.
        """
        if self.trace_hook is not None:
            self._emit_trace(
                "hole.needed",
                {"hole": closure.hole.name, "type": repr(closure.hole.type)},
            )
        suspension = Suspension(
            evaluator=self,
            current=current,
            environment=env,
            stack=tuple(stack),
            resumption_path=resumption_path,
        )
        self._suspension = suspension
        return Indeterminate(needed=closure, closures=(closure,), suspension=suspension)

    def resume(
        self, indeterminate: Indeterminate, fills: Mapping[str, Value]
    ) -> HeldValue:
        """Fill holes and continue an indeterminate run where it stopped.

        A suspended run continues from the step that needed a hole, so
        nothing before that step runs again; a run that finished with open
        holes in its value has those holes replaced by their fillings. A
        filling is a value evaluated under the bindings of the hole it
        fills, and may contain holes of its own. Fillings accumulate: a
        hole filled once stays filled for every later resumption of this
        evaluator.

        Parameters
        ----------
        indeterminate : Indeterminate
            The result of a run of this evaluator.
        fills : Mapping[str, Value]
            Fillings by hole name. The caller has checked each against its
            hole's goal.

        Returns
        -------
        HeldValue
            The run's value, or a further `Indeterminate` when it needs a
            hole that is still open.

        Raises
        ------
        EvaluationError
            If the suspension is not this evaluator's latest one (a
            suspension is a one-shot continuation), or the hole was needed
            inside host code, whose frames could not be suspended.
        """
        self._fills.update(fills)
        self._holes_live = True
        suspension = indeterminate.suspension
        if suspension is None:
            if indeterminate.value is None:
                raise EvaluationError(
                    f"hole ?{indeterminate.holes()[0]} was needed inside a foreign "
                    "handler clause, whose host frames cannot be suspended; run "
                    "the computation again with the filling"
                )
            return self._finish(indeterminate.value)
        if suspension is not self._suspension or suspension.evaluator is not self:
            raise EvaluationError(
                "an indeterminate run resumes once, from its latest suspension"
            )
        self._suspension = None
        stack = list(suspension.stack)
        try:
            result = self._run(
                suspension.current,
                Scope.of(suspension.environment),
                stack,
                suspension.resumption_path,
            )
        except _HoleNeededInHost as needed:
            self._drop_stack(tuple(stack))
            return Indeterminate(needed=needed.closure, closures=(needed.closure,))
        except BaseException:
            self._drop_stack(tuple(stack))
            raise
        return self._finish(result)

    def abandon(self, indeterminate: Indeterminate) -> None:
        """Release the handlers a suspended run holds, without resuming it.

        Parameters
        ----------
        indeterminate : Indeterminate
            The result of a run of this evaluator.
        """
        suspension = indeterminate.suspension
        if suspension is not None and suspension is self._suspension:
            self._suspension = None
            self._drop_stack(suspension.stack)

    def _literal(self, value: LiteralValue) -> object:
        """A literal as the machine holds it.

        Parameters
        ----------
        value : LiteralValue
            The literal.

        Returns
        -------
        object
            A tensor of the run's dtype for a literal of a numeric type,
            converted once per literal node and evaluator; the literal's
            data otherwise.
        """
        if number_kind(value.type) is None:
            return value.value
        scope = _CALLBACK_LITERALS.get()
        cache = scope[1] if scope is not None and scope[0] is self else self._literals
        cached = cache.get(value)
        if cached is None:
            cached = machine_value(value.type, value.value, self.numbers)
            cache[value] = cached
        return cached

    def _validate_handler_manifest(self, manifest: HandlerManifest) -> None:
        """Require every attached handler to match its declared signature.

        Parameters
        ----------
        manifest : HandlerManifest
            The manifest to check.

        Raises
        ------
        InvalidHandlerError
            If an attached handler's definition differs from the manifest's. A provider
            that supplied a handler for one signature must not answer for another,
            however alike the two look.
        """
        for id, runtime in self.attachments.handlers.items():
            expected = manifest.definitions.get(id)
            if expected is None:
                raise InvalidHandlerError(
                    f"runtime handler {id} is absent from the checked manifest"
                )
            if runtime.definition != expected:
                raise InvalidHandlerError(
                    f"runtime handler {id} does not match its checked definition"
                )

    def _begin_run(self) -> None:
        """Advance the run serial and reset the per-run counters."""
        self._run_serial += 1
        self._steps = 0
        self._call_serial = 0
        self._instance_serial = 0
        self._iteration_serial = 0
        self._return_serials.clear()

    def _next_return_address(self, handler: HandlerId) -> DynamicAddressFrame:
        """Allocate the next return activation of one authored declaration.

        Parameters
        ----------
        handler : HandlerId
            The declaration being installed.

        Returns
        -------
        DynamicAddressFrame
            The declaration identity and its per-run ordinal.
        """
        ordinal = self._return_serials.get(handler, 0) + 1
        self._return_serials[handler] = ordinal
        return DynamicAddressFrame(scope=_RETURN_SCOPE, key=f"{handler}#{ordinal}")

    def _resolve_clause_address(
        self,
        address: DynamicAddressFrame | HandlerClauseAddress,
        environment: Mapping[Local, HeldValue],
    ) -> DynamicAddressFrame:
        """Resolve captured instance or return bindings in an address.

        Parameters
        ----------
        address : DynamicAddressFrame or HandlerClauseAddress
            A fixed clause address or its captured components.
        environment : Mapping[Local, HeldValue]
            The bindings shared by the restored paths.

        Returns
        -------
        DynamicAddressFrame
            The exact relative clause address.

        Raises
        ------
        EvaluationError
            If a captured activation is not an instance or handler return address.
        """
        if isinstance(address, DynamicAddressFrame):
            return address
        captured: list[SiteId | DynamicAddressFrame] = []
        for component in address.captured:
            if isinstance(component, SiteId):
                captured.append(component)
            else:
                frame = self._value(component, environment)
                if not isinstance(frame, DynamicAddressFrame) or frame.scope not in (
                    "instance",
                    _RETURN_SCOPE,
                ):
                    raise EvaluationError("invalid captured scope address")
                captured.append(frame)
        return _clause_address(address.site, tuple(captured))

    def _tick(self) -> None:
        """Spend one step of the run's budget.

        Raises
        ------
        FuelExhaustedError
            If the budget is spent. Checked before every machine step, so
            a diverging computation stops within one step of its budget.
        """
        if self.fuel is None:
            return
        if self._steps >= self.fuel:
            raise FuelExhaustedError(self.fuel)
        self._steps += 1

    def _validator_at(self, type_: TypeExpr) -> RuntimeValidator:
        """The host validator an authored handler uses at one of its types.

        Parameters
        ----------
        type_ : TypeExpr
            The instantiated type at the boundary.

        Returns
        -------
        RuntimeValidator
            The configured validator, or one accepting everything when no
            validator source was given or it does not cover the type.
        """
        if self._type_validator is None:
            return _accept
        validator = self._type_validator(type_)
        return _accept if validator is None else validator

    @staticmethod
    def _clause_path(stack: Sequence[_Frame]) -> tuple[DynamicAddressFrame, ...]:
        """Find the active clause ancestry of a continuation.

        Parameters
        ----------
        stack : Sequence[_Frame]
            The machine stack, outermost frame first.

        Returns
        -------
        tuple[DynamicAddressFrame, ...]
            The ancestry set by the nearest clause or shot boundary.
        """
        for frame in reversed(stack):
            if isinstance(frame, _ClauseFrame):
                return frame.clause_path
            if isinstance(frame, _PathFrame) and frame.clause_path is not None:
                return frame.clause_path
        return ()

    @staticmethod
    def _iterations(stack: list[_Frame]) -> tuple[tuple[int, int], ...]:
        """The traversals and loops whose bodies are running, outermost first.

        Parameters
        ----------
        stack : list[_Frame]
            The machine stack.

        Returns
        -------
        tuple[tuple[int, int], ...]
            For each traversal or loop frame on the stack, its entry's
            serial and the index its body runs at.
        """
        return tuple(
            (frame.serial, len(frame.results))
            if isinstance(frame, _TraverseFrame)
            else (frame.serial, frame.position)
            for frame in stack
            if isinstance(frame, _TraverseFrame | _LoopFrame)
        )

    @staticmethod
    def _dynamic_path(stack: list[_Frame]) -> tuple[DynamicAddressFrame, ...]:
        """The call, local-instance, and operation-clause address frames.

        Parameters
        ----------
        stack : list[_Frame]
            The machine stack.

        Returns
        -------
        tuple[DynamicAddressFrame, ...]
            One frame per call, allocation, or iteration of a traversal or
            loop, followed by the active clause ancestry.
        """
        path: list[DynamicAddressFrame] = []
        for frame in stack:
            if isinstance(frame, _CallFrame):
                path.append(frame.activation.address)
            elif isinstance(frame, _RestoredTraceAddresses):
                path.extend(
                    entry.address if isinstance(entry, _CallActivation) else entry
                    for entry in frame.addresses
                )
            elif isinstance(frame, _InstanceFrame):
                path.append(frame.address)
            elif isinstance(frame, _TraverseFrame):
                path.append(
                    DynamicAddressFrame(scope="traverse", key=len(frame.results))
                )
            elif isinstance(frame, _LoopFrame):
                path.append(DynamicAddressFrame(scope="loop", key=frame.position))
            elif (
                isinstance(frame, _AnswerFrame)
                and frame.handler.return_address is not None
            ):
                path.append(frame.handler.return_address)
        return (*path, *Evaluator._clause_path(stack))

    def _drive_computation(
        self,
        computation: Computation,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        resumption_path: tuple[int, ...],
    ) -> object:
        """Run the machine until the computation and its stack are finished.

        Parameters
        ----------
        computation : Computation
            The term to run.
        environment : Mapping[Local, object]
            Values in scope.
        stack : list[_Frame]
            The machine's frame stack, mutated in place.
        resumption_path : tuple[int, ...]
            Which shot of which resumption is running, for addressing.

        Returns
        -------
        object
            The final value.

        Raises
        ------
        EvaluationError
            If a request reaches no handler, or a runtime rule is broken.
        """
        return self._run(computation, environment, stack, resumption_path)

    def _drive_value(
        self,
        value: object,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        resumption_path: tuple[int, ...],
        delimiter: _DelimiterFrame | None = None,
    ) -> object:
        """Unwind frames with a returned value until the stack is empty.

        Parameters
        ----------
        value : object
            The value being returned.
        environment : Scope[Local, HeldValue]
            Values in scope where the value was produced.
        stack : list[_Frame]
            The frame stack, mutated in place.
        resumption_path : tuple[int, ...]
            The current resumption address.
        delimiter : _DelimiterFrame or None
            The delimiter this drive installed and returns at; any other
            delimiter reached belongs to an enclosing host resumption and
            unwinds to it.

        Returns
        -------
        object
            The value that survives to the bottom, after every frame has
            answered.

        Raises
        ------
        EvaluationError
            If a frame's finalizer or return clause fails.
        """
        return self._run(
            _Returned(value=value), environment, stack, resumption_path, delimiter
        )

    def _run(  # noqa: C901, PLR0912, PLR0915
        self,
        current: Computation | _Returned,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        resumption_path: tuple[int, ...],
        delimiter: _DelimiterFrame | None = None,
    ) -> object:
        """The machine loop: reduce a computation or unwind a returned value.

        Explicitly stacked rather than recursive, so a deeply nested or
        recursive computation is bounded by memory rather than by the
        host's call depth. Only a foreign handler clause re-enters the
        machine, since its Python body must observe what its resumption
        produced; an authored clause and its resumptions run as frames of
        this loop.

        Parameters
        ----------
        current : Computation or _Returned
            The term to reduce, or the value flowing back into the stack.
        environment : Scope[Local, HeldValue]
            Values in scope.
        stack : list[_Frame]
            The machine's frame stack, mutated in place.
        resumption_path : tuple[int, ...]
            Which shot of which resumption is running, for addressing.
        delimiter : _DelimiterFrame or None
            The delimiter this run returns at. A different delimiter
            reached belongs to an enclosing host resumption, and the value
            unwinds to it; ``None`` returns at any delimiter, which is
            what a clause context's delimited evaluation wants.

        Returns
        -------
        object
            The final value, once the stack is empty or the run's
            delimiter is reached.

        Raises
        ------
        EvaluationError
            If a request reaches no handler, a call names no computation,
            a resumption breaks its grade, the budget runs out, or a host
            value fails validation.
        """
        env: Scope[Local, HeldValue] = environment
        tensor_result: torch.Tensor | None = None
        boundary = -1
        module = self._module
        can_compile = (
            module is not None
            and self._registry is not None
            and self.fuel is None
            and not self._holes_live
            and (self.trace_hook is None or self._passive_trace)
            and not evaluating()
            and self.numbers.real in ("float32", "float64")
        )
        while True:
            self._tick()
            if self._holes_live and delimiter is None:
                try:
                    self._inspected(current, env, stack)
                except _HoleNeeded as needed:
                    return self._suspend(
                        needed.closure, current, env, stack, resumption_path
                    )
            if isinstance(current, _Returned):
                value = current.value
                if tensor_result is not None and len(stack) == boundary:
                    # Only the outer continuation sees the region result.
                    value = tensor_result
                    current = _Returned(value=value)
                    tensor_result = None
                if not stack:
                    return value
                frame = stack.pop()
                if isinstance(frame, _DelimiterFrame):
                    if delimiter is not None and frame is not delimiter:
                        raise _HostUnwind(frame, value)
                    return value
                if isinstance(frame, _ResponseHookFrame):
                    current = _Returned(value=frame.hook(value))
                    continue
                if isinstance(frame, _BindFrame):
                    if tensor_result is None:
                        env = Scope.of(frame.environment).bind(frame.binder, value)
                    current = frame.then
                    continue
                if isinstance(frame, _TraverseFrame):
                    results = (*frame.results, value)
                    env = Scope.of(frame.environment)
                    if len(results) == frame.extent:
                        current = _Returned(
                            value=None
                            if tensor_result is not None
                            else _stacked(
                                list(results),
                                frame.traversal.result_type,
                                self.numbers,
                            )
                        )
                        continue
                    stack.append(frame.with_(results=results))
                    env = env.bind(
                        frame.traversal.binder,
                        self.numbers.number("integer", len(results)),
                    )
                    current = frame.traversal.body
                    continue
                if isinstance(frame, _LoopFrame):
                    position = frame.position + 1
                    states = (
                        (*frame.states, value) if frame.loop.collect else frame.states
                    )
                    env = Scope.of(frame.environment)
                    if position == frame.extent:
                        current = _Returned(
                            value=_stacked(
                                list(states), frame.loop.result_type, self.numbers
                            )
                            if frame.loop.collect
                            else value
                        )
                        continue
                    stack.append(frame.with_(position=position, states=states))
                    state, index = frame.loop.binders
                    env = env.bind(state, value).bind(
                        index, self.numbers.number("integer", position)
                    )
                    current = frame.loop.body
                    continue
                if isinstance(frame, _PathFrame):
                    resumption_path = frame.resumption_path
                    continue
                if isinstance(frame, _PureFrame):
                    env = Scope.of(frame.environment)
                    continue
                if isinstance(frame, _CallFrame):
                    if self.trace_hook is not None:
                        self._emit_trace(
                            "call.returned",
                            {
                                "computation": frame.activation.name,
                                "serial": frame.activation.serial,
                            },
                        )
                    env = Scope.of(frame.environment)
                    continue
                if isinstance(frame, _RestoredTraceAddresses | _MaskFrame):
                    continue
                if isinstance(frame, _InstanceFrame):
                    if self.trace_hook is not None:
                        self._emit_trace(
                            "instance.released",
                            {"instance": str(frame.instance), "serial": frame.serial},
                        )
                    continue
                if isinstance(frame, _HandlerFrame):
                    handler = frame.handler
                    try:
                        _validate(
                            value,
                            handler.input_validator,
                            frame.definition.input_type,
                            f"return input of handler {frame.definition.name!r}",
                        )
                    except BaseException:
                        frame.lifecycle.drop()
                        raise
                    authored = frame.definition.return_clause
                    if (
                        frame.definition.implementation == "authored"
                        and authored is not None
                    ):
                        stack.append(_AnswerFrame(handler=frame))
                        env = frame.bindings().bind(authored.binder, value)
                        current = authored.body
                        continue
                    try:
                        context = ClauseContext(
                            self,
                            frame.environment,
                            tuple(stack),
                            resumption_path,
                            None,
                            frame.arguments,
                        )
                        answer = handler.return_clause(value, context)
                        answer = self._resolve_clause_answer(answer, context)
                    except BaseException:
                        frame.lifecycle.drop()
                        raise
                    self._finish_handler(frame, answer)
                    current = _Returned(value=answer)
                    env = Scope.of(frame.environment)
                    continue
                if isinstance(frame, _AnswerFrame):
                    self._finish_handler(frame.handler, value)
                    env = Scope.of(frame.handler.environment)
                    continue
                if isinstance(frame, _ClauseFrame):
                    resumption = frame.resumption
                    completed = False
                    try:
                        resumption._check_completed()
                        _validate(
                            value,
                            frame.handler.output_validator,
                            frame.definition.output_type,
                            f"operation result of handler {frame.definition.name!r}",
                        )
                        completed = True
                    finally:
                        resumption._close_handled_capture(
                            abandon_owned_clauses=resumption.grade
                            is ResumptionGrade.ZERO,
                            retire_omega_capture=(
                                completed and resumption._omega_owner is not None
                            ),
                        )
                    if self.trace_hook is not None:
                        self._emit_trace(
                            "clause.answered",
                            {
                                "handler": frame.definition.name,
                                "operation": str(resumption._request.operation),
                            },
                        )
                    env = Scope.of(frame.environment)
                    resumption_path = frame.resumption_path
                    continue
                raise AssertionError(f"unknown evaluator frame {frame!r}")
            if isinstance(current, Perform):
                runtime_request = RuntimeRequest(
                    core=current.request,
                    arguments=tuple(
                        self._value(argument, env)
                        for argument in current.request.arguments
                    ),
                    resumption_path=resumption_path,
                    dynamic_path=self._dynamic_path(stack),
                    iterations=self._iterations(stack),
                )
                if self.trace_hook is not None:
                    self._emit_trace(
                        "operation.requested",
                        {
                            "operation": str(runtime_request.operation),
                            "instance": str(runtime_request.instance),
                            "address": runtime_request.address,
                        },
                    )
                outcome = self._dispatch(runtime_request, env, stack, len(stack) - 1)
                if isinstance(outcome, _Continue):
                    current = outcome.current
                    env = Scope.of(outcome.environment)
                    resumption_path = outcome.resumption_path
                    continue
                return outcome
            # Lower only the data path. Even a pure call can replace a
            # tail frame or advance the addresses of a later operation.
            # Traverse the same control frames, skipping their data until
            # we return to the continuation that requested this region.
            if (
                can_compile
                and tensor_result is None
                and module is not None
                and (
                    isinstance(current, Traverse)
                    or isinstance(current, Bind)
                    and isinstance(current.first, (Return, Call, Bind, Traverse))
                    and (
                        tensor_shape(current.binder.type) is not None
                        or isinstance(current.binder.type, RecordType)
                    )
                    or isinstance(current, Return)
                    and isinstance(current.value, (Comprehension, LetValue))
                )
            ):
                tensor_result = _tensor_compile.try_region(
                    module, current, env, self.numbers
                )
                boundary = len(stack)
                if tensor_result is not None and (
                    not stack or boundary == 1 and isinstance(stack[0], _CallFrame)
                ):
                    self._entry_region = current
            current, env, resumption_path = self._reduce(
                current, env, stack, resumption_path, compiled=tensor_result is not None
            )

    def _reduce(
        self,
        term: Computation,
        env: Scope[Local, HeldValue],
        stack: list[_Frame],
        resumption_path: tuple[int, ...],
        *,
        compiled: bool,
    ) -> tuple[Computation | _Returned, Scope[Local, HeldValue], tuple[int, ...]]:
        """Take one machine step on a term other than an effect request.

        Parameters
        ----------
        term
            Computation to reduce.
        env
            Lexical bindings at this step.
        stack
            The machine stack. A step can push or replace a continuation.
        resumption_path
            Current resumption address.
        compiled
            The tensor graph already computed the data for this step.

        Returns
        -------
        tuple
            Next term or returned value, scope and resumption path.

        Raises
        ------
        EvaluationError
            The current term cannot be evaluated.
        TypeError
            The computation is unknown.
        """
        current: Computation | _Returned = term
        if isinstance(current, Return):
            current = _Returned(
                value=None if compiled else self._held(current.value, env)
            )
            return current, env, resumption_path
        if isinstance(current, Bind):
            stack.append(
                _BindFrame(binder=current.binder, then=current.then, environment=env)
            )
            current = current.first
            return current, env, resumption_path
        if isinstance(current, Traverse):
            # the body runs at each index in order; the frame collects
            # each run's result and starts the next
            extent = _extent(PlateAxis(name="traverse", size=current.extent))
            if extent == 0:
                current = _Returned(
                    value=_stacked([], current.result_type, self.numbers)
                )
                return current, env, resumption_path
            batched = (
                None
                if compiled
                else _traversal_batching.batched_traversal(
                    current,
                    extent,
                    self._computations,
                    _instantiate_computation,
                    self._handler_for,
                    self._value,
                    lambda term, scope: self._run(
                        term, Scope(scope.items()), [], resumption_path
                    ),
                    env,
                    lambda position: self.numbers.number("integer", position),
                )
            )
            if batched is not None:
                # a traversal of relation queries is one engine request
                current = _Returned(value=batched)
                return current, env, resumption_path
            self._iteration_serial += 1
            stack.append(
                _TraverseFrame(
                    traversal=current,
                    extent=extent,
                    results=(),
                    environment=env,
                    serial=self._iteration_serial,
                )
            )
            env = Scope.of(env).bind(current.binder, self.numbers.number("integer", 0))
            current = current.body
            return current, env, resumption_path
        if isinstance(current, Loop):
            # the body runs at each index in order, each run's result
            # the next run's state
            extent = (
                _extent(PlateAxis(name="loop", size=current.extent))
                if current.extent is not None
                else trip_count(self._value(cast(Value, current.count), env))
            )
            initial = self._held(current.initial, env)
            if extent == 0:
                current = _Returned(
                    value=_stacked([], current.result_type, self.numbers)
                    if current.collect
                    else initial
                )
                return current, env, resumption_path
            self._iteration_serial += 1
            stack.append(
                _LoopFrame(
                    loop=current,
                    extent=extent,
                    position=0,
                    states=(),
                    environment=env,
                    serial=self._iteration_serial,
                )
            )
            state, index = current.binders
            env = (
                Scope.of(env)
                .bind(state, initial)
                .bind(index, self.numbers.number("integer", 0))
            )
            current = current.body
            return current, env, resumption_path
        if isinstance(current, Handle):
            handler = self._handler_for(current.handler)
            definition = self._instantiate_handler_definition(
                handler.definition,
                current.static_arguments,
            )
            if definition.implementation == "authored":
                handler = self._authored_runtime(handler, definition)
            elif isinstance(handler.context_factory, _ParametricContexts):
                handler = handler.context_factory.specialize(definition)
                if handler.definition != definition:
                    raise InvalidHandlerError(
                        f"specialization of {definition.name!r} changed its checked definition"
                    )
            arguments = tuple(
                self._value(argument, env) for argument in current.arguments
            )
            self._validate_parameters(definition, arguments)
            lifecycle = self._install_handler(handler)
            if self.trace_hook is not None:
                self._emit_trace(
                    "handler.entered",
                    {
                        "handler": definition.name,
                        "handler_id": str(current.handler),
                        "instance": str(current.instance),
                    },
                )
            stack.append(
                _HandlerFrame(
                    instance=current.instance,
                    lifecycle=lifecycle,
                    definition=definition,
                    environment=env,
                    arguments=arguments,
                    return_address=(
                        self._next_return_address(definition.id)
                        if _return_observes_address(definition)
                        else None
                    ),
                )
            )
            current = current.computation
            return current, env, resumption_path
        if isinstance(current, If):
            condition = self._value(current.condition, env)
            try:
                taken = decide(condition, "an if condition")
            except TypeError as error:
                raise EvaluationError(
                    "QIEC if condition did not evaluate to a Boolean"
                ) from error
            current = current.then if taken else current.otherwise
            return current, env, resumption_path
        if isinstance(current, Case):
            scrutinee = self._head(self._held(current.scrutinee, env))
            if not isinstance(scrutinee, RuntimeConstructor):
                raise EvaluationError(
                    "QIEC case scrutinee did not evaluate to a constructor"
                )
            branch = current.branch(scrutinee.constructor)
            if branch is None and current.otherwise is not None:
                return current.otherwise, env, resumption_path
            if branch is None:
                raise EvaluationError(
                    f"no reachable case branch for constructor {scrutinee.constructor}"
                )
            if len(branch.fields) != len(scrutinee.fields):
                raise EvaluationError(
                    "checked case branch/runtime constructor arity mismatch"
                )
            fields, body = branch.fields, branch.body
            if branch.static_arguments:
                # The stored constructor arguments begin with the
                # family's parameters, which the branch does not bind.
                result = scrutinee.result_type
                if not isinstance(result, TypeApplication):
                    raise EvaluationError(
                        "a case constructor must inhabit an indexed family"
                    )
                parameters = len(result.arguments) - len(current.motive.indices)
                actual = scrutinee.static_arguments
                if parameters < 0 or len(actual) != parameters + len(
                    branch.static_arguments
                ):
                    raise EvaluationError(
                        "checked case branch/runtime constructor static arity mismatch"
                    )
                fields, body = _instantiate_branch(branch, actual[parameters:])
            env = env.extend(zip(fields, scrutinee.fields, strict=True))
            current = body
            return current, env, resumption_path
        if isinstance(current, CallAddress):
            callee = self._computations[current.callee]
            history: tuple[tuple[ComputationId, SourceOrigin], ...] | None = (
                (callee.id, current.origin),
            )
            if current.previous is not None:
                previous = self._value(current.previous, env)
                if not isinstance(previous, _CallActivation):
                    raise EvaluationError("invalid previous call address")
                history = _replaced_call_history(previous, callee.id, current.origin)
            self._call_serial += 1
            current = _Returned(
                value=_CallActivation(
                    callee=callee.id,
                    name=callee.name,
                    serial=self._call_serial,
                    call_history=history,
                )
            )
            return current, env, resumption_path
        if isinstance(current, InstanceAddress):
            self._instance_serial += 1
            current = _Returned(
                value=DynamicAddressFrame(scope="instance", key=self._instance_serial)
            )
            return current, env, resumption_path
        if isinstance(current, HandlerReturnAddress):
            current = _Returned(value=self._next_return_address(current.handler))
            return current, env, resumption_path
        if isinstance(current, WithTraceAddresses):
            addresses = tuple(
                self._value(address, env) for address in current.addresses
            )
            previous = (
                None if current.previous is None else self._value(current.previous, env)
            )
            if (
                not all(
                    isinstance(address, _CallActivation)
                    or isinstance(address, DynamicAddressFrame)
                    and address.scope in ("instance", _RETURN_SCOPE)
                    for address in addresses
                )
                or previous is not None
                and not isinstance(previous, _CallActivation)
            ):
                raise EvaluationError("invalid restored trace addresses")
            if current.resumptions or current.clauses:
                clauses = (
                    (
                        *self._clause_path(stack),
                        *(
                            self._resolve_clause_address(clause, env)
                            for clause in current.clauses
                        ),
                    )
                    if current.clauses
                    else None
                )
                stack.append(
                    _PathFrame(resumption_path=resumption_path, clause_path=clauses)
                )
                resumption_path = (*resumption_path, *current.resumptions)
            stack.append(
                _RestoredTraceAddresses(
                    addresses=cast(
                        tuple[_CallActivation | DynamicAddressFrame, ...], addresses
                    ),
                    previous=previous,
                )
            )
            current = current.body
            return current, env, resumption_path
        if isinstance(current, ApplyPure):
            callee = self._computations.get(current.callee)
            if (
                callee is None
                or callee.telescope
                or callee.type.effects != EMPTY_ROW
                or callee.type.result != current.result_type
                or len(callee.parameters) != len(current.arguments)
                or (
                    callee.id not in self._pure_callees
                    and not _address_inert(callee.body, self._record_layouts())
                )
            ):
                raise EvaluationError(
                    f"invalid address-inert definition in pure application {current.callee}"
                )
            self._pure_callees.add(callee.id)
            arguments = tuple(
                self._held(argument, env) for argument in current.arguments
            )
            stack.append(_PureFrame(environment=env))
            env = Scope(zip(callee.parameters, arguments, strict=True))
            current = callee.body
            return current, env, resumption_path
        if isinstance(current, Call):
            callee = self._computations.get(current.callee)
            if callee is None:
                raise UnknownComputationError(
                    f"call to {current.name!r} names computation "
                    f"{current.callee}, which this evaluator has no body for"
                )
            try:
                parameters, body = _instantiate_computation(
                    callee, current.static_arguments
                )
            except (TypeError, ValueError) as error:
                raise EvaluationError(
                    f"invalid static arguments in call to {current.name!r}: {error}"
                ) from error
            if len(current.arguments) != len(callee.parameters):
                raise EvaluationError(
                    f"call to {current.name!r} supplies "
                    f"{len(current.arguments)} arguments; the computation "
                    f"takes {len(callee.parameters)}"
                )
            bindings = (
                None
                if compiled
                else tuple(self._held(argument, env) for argument in current.arguments)
            )
            self._enter_call(callee.id, callee.name, current.origin, env, stack)
            if bindings is not None:
                env = Scope(zip(parameters, bindings, strict=True))
            current = body
            return current, env, resumption_path
        if isinstance(current, Apply):
            closure = self._head(self._held(current.function, env))
            if not isinstance(closure, RuntimeClosure):
                raise EvaluationError(
                    "an application met a value that is not a function"
                )
            argument = self._held(current.argument, env)
            self._enter_call(
                closure.function.code,
                closure.function.name,
                current.origin,
                env,
                stack,
            )
            env = closure.bindings().bind(closure.function.parameter, argument)
            current = closure.function.body
            return current, env, resumption_path
        if isinstance(current, VariantCase):
            variant = self._variant(current.scrutinee, env)
            chosen = next(
                (
                    branch
                    for branch in current.branches
                    if branch.label == variant.label
                ),
                None,
            )
            if chosen is None:
                raise EvaluationError(
                    f"no variant case branch for alternative {variant.label!r}"
                )
            env = env.bind(chosen.binder, variant.payload)
            current = chosen.body
            return current, env, resumption_path
        if isinstance(current, SumCase):
            element = self._value(current.scrutinee, env)
            if not isinstance(element, RuntimeInjection) or not (
                0 <= element.position < len(current.branches)
            ):
                raise EvaluationError(
                    "a case on a sum met a value that is not an element of it"
                )
            chosen_summand = current.branches[element.position]
            env = env.bind(chosen_summand.binder, element.payload)
            current = chosen_summand.body
            return current, env, resumption_path
        if isinstance(current, VariantSplit):
            variant = self._variant(current.scrutinee, env)
            side = (
                current.left
                if variant.label in _row_labels(current.left.binder.type)
                else current.right
            )
            if variant.label not in _row_labels(side.binder.type):
                raise EvaluationError(
                    f"alternative {variant.label!r} is in neither part of a split"
                )
            env = env.bind(side.binder, variant)
            current = side.body
            return current, env, resumption_path
        if isinstance(current, LetRec):
            env = env.extend(
                (
                    binding.binder,
                    RuntimeClosure(
                        function=binding.function,
                        environment=env,
                        group=current.bindings,
                    ),
                )
                for binding in current.bindings
            )
            current = current.body
            return current, env, resumption_path
        if isinstance(current, Mask):
            stack.append(_MaskFrame(instance=current.instance))
            current = current.body
            return current, env, resumption_path
        if isinstance(current, NewInstance):
            self._instance_serial += 1
            serial = self._instance_serial
            if self.trace_hook is not None:
                self._emit_trace(
                    "instance.allocated",
                    {
                        "instance": str(current.instance),
                        "effect": current.effect.name,
                        "serial": serial,
                        "site": str(current.origin.site_id()),
                    },
                )
            stack.append(_InstanceFrame(instance=current.instance, serial=serial))
            current = current.body
            return current, env, resumption_path
        if isinstance(current, Resume):
            clause = next(
                (
                    frame
                    for frame in reversed(stack)
                    if isinstance(frame, _ClauseFrame | _DelimiterFrame)
                ),
                None,
            )
            if not isinstance(clause, _ClauseFrame):
                raise ResumptionUsageError(
                    "resume was reached outside an authored handler clause"
                )
            value = self._value(current.value, env)
            shot_frames, shot_path = clause.resumption._begin_shot(
                value,
                tuple(self._value(argument, env) for argument in current.arguments),
            )
            stack.append(
                _PathFrame(
                    resumption_path=resumption_path,
                    clause_path=self._clause_path(clause.resumption._outer_stack),
                )
            )
            stack.extend(shot_frames)
            env = Scope.of(clause.resumption._captured_environment)
            resumption_path = shot_path
            current = _Returned(value=value)
            return current, env, resumption_path
        raise TypeError(f"unsupported QIEC computation {type(current).__name__}")

    def _evaluate_member(
        self,
        member: ComputationId,
        statics: tuple[IndexLiteral, ...],
        arguments: tuple[HeldValue, ...],
    ) -> HeldValue:
        """Run a pure member of a declared family inside this evaluator.

        Parameters
        ----------
        member : ComputationId
            The member's computation.
        statics : tuple[IndexLiteral, ...]
            Its static binders' extents at this use.
        arguments : tuple[HeldValue, ...]
            Its value arguments.

        Returns
        -------
        HeldValue
            What the member returns.

        Raises
        ------
        EvaluationError
            If the evaluator has no body for the member or the arguments
            do not fit its parameters.
        """
        callee = self._computations.get(member)
        if callee is None:
            raise EvaluationError(f"no body for declared member {member}")
        parameters, body = _instantiate_computation(callee, statics)
        if len(parameters) != len(arguments):
            raise EvaluationError(
                f"declared member {callee.name!r} takes {len(parameters)} "
                f"arguments, given {len(arguments)}"
            )
        scope = Scope(zip(parameters, arguments, strict=True))
        # The member has no effects and returns a numeric value. When
        # different points select different arms, map each arm over just
        # those points so one nonarrival need not serialize the plate.
        if isinstance(body, If) and evaluating():
            self._tick()
            condition = self._value(body.condition, scope)
            if isinstance(condition, torch.Tensor) and depends_on_position(condition):
                return branch(
                    condition,
                    lambda args: self._run(
                        body.then, Scope(zip(parameters, args, strict=True)), [], ()
                    ),
                    lambda args: self._run(
                        body.otherwise,
                        Scope(zip(parameters, args, strict=True)),
                        [],
                        (),
                    ),
                    arguments,
                )
            body = body.then if decide(condition, "an if condition") else body.otherwise
        return self._run(body, scope, [], ())

    def _enter_call(
        self,
        callee: ComputationId,
        name: str,
        origin: SourceOrigin,
        env: Scope[Local, HeldValue],
        stack: list[_Frame],
    ) -> None:
        """Push the frame of a call, giving it its address.

        A call of a named computation and an application of a function
        value both enter through here, so the two allocate addresses in
        one sequence.

        Parameters
        ----------
        callee : ComputationId
            The identity of the code entered.
        name : str
            Its display name, which the address carries.
        origin : SourceOrigin
            The call site.
        env : Scope[Local, HeldValue]
            The caller's bindings.
        stack : list[_Frame]
            The machine stack, extended in place.
        """
        self._call_serial += 1
        serial = self._call_serial
        # A call with nothing pending in the caller is a tail call: the
        # caller's frame has no further use, so it is left rather than
        # kept beneath the callee, and a tail-recursive loop runs in
        # constant stack.
        call_history: tuple[tuple[ComputationId, SourceOrigin], ...] | None = (
            (callee, origin),
        )
        if stack and isinstance(finished := stack[-1], _CallFrame):
            stack.pop()
            call_history = _replaced_call_history(finished.activation, callee, origin)
            if self.trace_hook is not None:
                self._emit_trace(
                    "call.returned",
                    {
                        "computation": finished.activation.name,
                        "serial": finished.activation.serial,
                        "tail": True,
                    },
                )
            caller_environment: Mapping[Local, HeldValue] = Scope.of(
                finished.environment
            )
        else:
            caller_environment = env
            if (
                stack
                and isinstance(restored := stack[-1], _RestoredTraceAddresses)
                and restored.previous is not None
            ):
                call_history = _replaced_call_history(restored.previous, callee, origin)
        if self.trace_hook is not None:
            self._emit_trace(
                "call.entered",
                {
                    "computation": name,
                    "callee": str(callee),
                    "serial": serial,
                    "site": str(origin.site_id()),
                },
            )
        stack.append(
            _CallFrame(
                activation=_CallActivation(
                    callee=callee,
                    name=name,
                    serial=serial,
                    call_history=call_history,
                ),
                environment=caller_environment,
            )
        )

    def _validate_parameters(
        self, definition: HandlerDef, arguments: tuple[HeldValue, ...]
    ) -> None:
        """Check the values a handler's parameters are given.

        Parameters
        ----------
        definition : HandlerDef
            The instantiated handler.
        arguments : tuple[HeldValue, ...]
            The values, in declaration order.

        Raises
        ------
        InvalidHandlerError
            If there is not exactly one value per parameter.
        RuntimeTypeMismatch
            If a value does not inhabit its parameter's type.
        """
        if len(arguments) != len(definition.parameters):
            raise InvalidHandlerError(
                f"handler {definition.name!r} declares "
                f"{len(definition.parameters)} parameter(s); "
                f"{len(arguments)} value(s) were given"
            )
        for parameter, argument in zip(definition.parameters, arguments, strict=True):
            _validate(
                argument,
                self._validator_at(parameter.type),
                parameter.type,
                f"parameter {parameter.name!r} of handler {definition.name!r}",
            )

    def _finish_handler(self, frame: _HandlerFrame, answer: object) -> None:
        """Validate a handler's answer and finalize its installation.

        Parameters
        ----------
        frame : _HandlerFrame
            The handler frame being left.
        answer : object
            What the return clause produced.

        Raises
        ------
        RuntimeTypeMismatch
            If the answer does not inhabit the handler's output type. The
            installation is dropped rather than exited before the error
            propagates.
        """
        try:
            _validate(
                answer,
                frame.handler.output_validator,
                frame.definition.output_type,
                f"return result of handler {frame.definition.name!r}",
            )
        except BaseException:
            frame.lifecycle.drop()
            raise
        frame.lifecycle.exit()
        if self.trace_hook is not None:
            self._emit_trace(
                "handler.returned",
                {
                    "handler": frame.definition.name,
                    "instance": str(frame.instance),
                },
            )

    def _handler_for(self, handler: HandlerId) -> RuntimeHandler:
        """Find the runtime handler a ``handle`` installs.

        Parameters
        ----------
        handler : HandlerId
            The handler named by the term.

        Returns
        -------
        RuntimeHandler
            The attached handler, or, for an authored declaration with no
            attachment, a handler carrying only the declaration and the
            validators at its boundaries. An attachment for an authored
            handler is honored when present, which is how an optimized
            foreign implementation can stand in for the authored bodies.

        Raises
        ------
        MissingAttachmentError
            If the handler is neither attached nor an authored declaration
            of the evaluator's module.
        """
        definition = self._handler_definitions.get(handler)
        attached = self.attachments.handlers.get(handler)
        if attached is not None:
            if (
                definition is not None and _has_resumption_interval(definition)
            ) or _has_resumption_interval(attached.definition):
                raise InvalidHandlerError(
                    "resumption interval cannot use a foreign attachment"
                )
            return attached
        if definition is None or definition.implementation != "authored":
            raise MissingAttachmentError(
                f"no runtime clauses are attached for handler {handler}"
            )
        return RuntimeHandler(
            definition=definition,
            clauses={
                clause.operation: RuntimeClause(
                    invoke=_authored_clause, result_validator=_accept
                )
                for clause in definition.clauses
            },
            duplicable_context=True,
        )

    def _authored_runtime(
        self,
        prototype: RuntimeHandler,
        definition: HandlerDef,
    ) -> RuntimeHandler:
        """Attach validators to an authored handler at its instantiated types.

        Parameters
        ----------
        prototype : RuntimeHandler
            The handler as found, carrying the uninstantiated declaration.
        definition : HandlerDef
            The declaration with its telescope instantiated.

        Returns
        -------
        RuntimeHandler
            A handler over the instantiated declaration whose input and
            output validators come from the evaluator's type validator.
            The validator for a resumed value depends on the request's
            own static arguments, so dispatch chooses it per request. A
            foreign attachment standing in for an authored handler keeps
            its own validators.
        """
        if any(
            clause.invoke is not _authored_clause
            for clause in prototype.clauses.values()
        ):
            return prototype.with_(definition=definition)
        return RuntimeHandler(
            definition=definition,
            clauses=dict(prototype.clauses),
            input_validator=self._validator_at(definition.input_type),
            output_validator=self._validator_at(definition.output_type),
            duplicable_context=True,
        )

    def _dispatch(
        self,
        request: RuntimeRequest,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        search_index: int,
    ) -> object:
        """Find the handler for a request and run its clause.

        The search runs outward from the request, so the innermost
        handler of the named instance answers, and a partial handler that
        does not cover the operation forwards to the next one out. A
        foreign clause runs here as host code and its answer is handed
        back to the machine; an authored clause is not run here at all,
        but set up as machine frames for the caller's loop to reduce.

        Parameters
        ----------
        request : EffectRequest
            The request to answer.
        environment : Mapping[Local, object]
            Values in scope at the request.
        stack : list[_Frame]
            The frame stack, searched outward for a handler.
        search_index : int
            Where in the stack to begin looking, so a forwarded request
            resumes the search outside the handler that forwarded it
            rather than finding that handler again.

        Returns
        -------
        _Continue
            The state the machine continues from: the clause's answer
            flowing into the handler's outer continuation, or an authored
            clause body about to run above its clause frame. The stack is
            truncated to that continuation in place.

        Raises
        ------
        UnhandledEffectError
            If no handler at or below `search_index` covers the request.
        ResumptionUsageError
            If the clause misuses its resumption.
        InvalidHandlerError
            If the handler disagrees with the request's interface, a total
            handler lacks a clause or forwards, or an authored clause has
            no body or the wrong arity.
        """
        index = search_index
        skipped = 0
        while index >= 0:
            frame = stack[index]
            if isinstance(frame, _MaskFrame) and frame.instance == request.instance:
                skipped += 1
                index -= 1
                continue
            if (
                not isinstance(frame, _HandlerFrame)
                or frame.instance != request.instance
            ):
                index -= 1
                continue
            if skipped:
                # A mask between the request and this handler routes the
                # request past it, as a tunnel past a handler the code
                # that installed it was never given this request for.
                skipped -= 1
                index -= 1
                continue
            handler = frame.handler
            definition = frame.definition
            if definition.effect != request.core.effect:
                raise InvalidHandlerError(
                    f"handler {definition.name!r} and request disagree about "
                    f"the interface of lexical instance {request.instance}"
                )
            structural_clause = definition.clause(request.operation)
            if structural_clause is None:
                if definition.total:
                    raise InvalidHandlerError(
                        f"total handler {definition.name!r} has no clause for "
                        f"operation {request.operation}"
                    )
                index -= 1
                continue

            runtime_clause = handler.clauses[request.operation]
            if self.trace_hook is not None:
                self._emit_trace(
                    "operation.handled",
                    {
                        "operation": str(request.operation),
                        "instance": str(request.instance),
                        "handler": definition.name,
                        "grade": structural_clause.grade.value,
                    },
                )
            outer_stack = tuple(stack[:index])
            captured_stack = tuple(stack[index:])
            # Captured frames unwind from the top. The lowest path
            # boundary in the capture is the last one crossed on exit.
            outside_path = next(
                (
                    captured.resumption_path
                    for captured in captured_stack
                    if isinstance(captured, _PathFrame | _ClauseFrame)
                ),
                request.resumption_path,
            )
            if runtime_clause.invoke is _authored_clause:
                body = structural_clause.body
                if body is None:
                    raise InvalidHandlerError(
                        f"authored handler {definition.name!r} has no body for "
                        f"operation {request.operation}"
                    )
                if len(structural_clause.parameters) != len(request.arguments):
                    raise InvalidHandlerError(
                        f"clause for {request.operation} binds "
                        f"{len(structural_clause.parameters)} parameters; the "
                        f"request carries {len(request.arguments)}"
                    )
                parameters = structural_clause.parameters
                if request.core.static_arguments:
                    telescope = (
                        self._operation_telescopes.get(request.operation, ())
                        if self._registry is None
                        else self._registry.operation(request.operation)[1].telescope
                    )
                    if not telescope:
                        raise InvalidHandlerError(
                            f"no checked telescope for operation {request.operation}"
                        )
                    statics = instantiate_telescope(
                        telescope, request.core.static_arguments
                    )
                    parameters = tuple(
                        Local(
                            name=parameter.name,
                            type=substitute_type(parameter.type, statics),
                        )
                        for parameter in parameters
                    )
                    body = substitute_computation(body, statics)
                resumption = Resumption(
                    self,
                    request,
                    structural_clause.grade,
                    environment,
                    captured_stack,
                    outer_stack,
                    self._validator_at(request.core.result_type),
                    request.resumption_path,
                )
                clause_path = tuple(
                    address
                    for address in (
                        *request.dynamic_path,
                        *request.core.origin.dynamic_path,
                    )
                    if address.scope == _CLAUSE_SCOPE
                )
                if structural_clause.grade is ResumptionGrade.LINEAR:
                    captured_path: list[SiteId | int | DynamicAddressFrame] = []
                    for captured in captured_stack:
                        if isinstance(captured, _CallFrame):
                            addresses = (captured.activation,)
                        elif isinstance(captured, _InstanceFrame):
                            addresses = (captured.address,)
                        elif isinstance(captured, _RestoredTraceAddresses):
                            addresses = captured.addresses
                        elif (
                            isinstance(captured, _AnswerFrame)
                            and captured.handler.return_address is not None
                        ):
                            captured_path.append(captured.handler.return_address)
                            continue
                        else:
                            continue
                        for address in addresses:
                            if isinstance(address, DynamicAddressFrame):
                                captured_path.append(address)
                            elif address.call_history is None:
                                captured_path.append(address.serial)
                            else:
                                captured_path.extend(
                                    origin.site_id()
                                    for _, origin in address.call_history
                                )
                    clause_path = (
                        *clause_path,
                        _clause_address(
                            request.core.origin.static_site, tuple(captured_path)
                        ),
                    )
                del stack[index:]
                stack.append(
                    _ClauseFrame(
                        resumption=resumption,
                        definition=definition,
                        handler=handler,
                        environment=frame.environment,
                        resumption_path=outside_path,
                        clause_path=clause_path,
                    )
                )
                if self.trace_hook is not None:
                    self._emit_trace(
                        "clause.entered",
                        {
                            "handler": definition.name,
                            "operation": str(request.operation),
                            "grade": structural_clause.grade.value,
                        },
                    )
                clause_environment = frame.bindings().extend(
                    zip(parameters, request.arguments, strict=True)
                )
                return _Continue(
                    current=body,
                    environment=clause_environment,
                    resumption_path=request.resumption_path,
                )
            resumption = Resumption(
                self,
                request,
                structural_clause.grade,
                environment,
                captured_stack,
                outer_stack,
                runtime_clause.result_validator,
                request.resumption_path,
            )
            context = ClauseContext(
                self,
                frame.environment,
                outer_stack,
                request.resumption_path,
                request,
                frame.arguments,
            )
            try:
                answer = runtime_clause.invoke(request, resumption, context)
            except BaseException:
                resumption._close_handled_capture()
                raise
            if isinstance(answer, TailResume):
                if resumption.calls:
                    resumption._close_handled_capture()
                    raise ResumptionUsageError(
                        "a clause cannot both invoke its resumption and resume in "
                        "tail position"
                    )
                shot_frames, shot_path = resumption._begin_shot(
                    answer.value, answer.arguments
                )
                del stack[index:]
                if not (
                    stack
                    and isinstance(stack[-1], _PathFrame)
                    and stack[-1].clause_path is None
                ):
                    # Two adjacent restoring frames return to the outer
                    # one's address, so a tail resumption under one
                    # restores nothing more; pushing it anyway would grow
                    # the stack by a frame per answered request.
                    stack.append(_PathFrame(resumption_path=outside_path))
                stack.extend(shot_frames)
                return _Continue(
                    current=_Returned(value=answer.value),
                    environment=Scope.of(resumption._captured_environment),
                    resumption_path=shot_path,
                )
            if isinstance(answer, Forward):
                if resumption.calls:
                    resumption._close_handled_capture()
                    raise ResumptionUsageError(
                        "a forwarding clause cannot also invoke its resumption"
                    )
                if definition.total:
                    resumption._close_handled_capture()
                    raise InvalidHandlerError(
                        f"total handler {definition.name!r} attempted to forward"
                    )
                # Forwarding preserves the live captured continuation for the
                # outer handler, but an omega-only pristine snapshot is dead.
                resumption._release_forward_seed()
                if answer.on_response is not None:
                    stack.append(_ResponseHookFrame(hook=answer.on_response))
                if self.trace_hook is not None:
                    self._emit_trace(
                        "operation.forwarded",
                        {
                            "operation": str(request.operation),
                            "instance": str(request.instance),
                            "handler": definition.name,
                        },
                    )
                index -= 1
                continue

            try:
                resumption._check_completed()
                answer = self._resolve_clause_answer(answer, context)
                _validate(
                    answer,
                    handler.output_validator,
                    definition.output_type,
                    f"operation result of handler {definition.name!r}",
                )
            finally:
                resumption._close_handled_capture()
            del stack[index:]
            return _Continue(
                current=_Returned(value=answer),
                environment=Scope.of(frame.environment),
                resumption_path=outside_path,
            )
        if self.trace_hook is not None:
            self._emit_trace(
                "operation.unhandled",
                {
                    "operation": str(request.operation),
                    "instance": str(request.instance),
                    "address": request.address,
                },
            )
        raise UnhandledEffectError(request.core)

    def _resolve_clause_answer(
        self,
        answer: object,
        context: ClauseContext,
    ) -> object:
        """Interpret a clause's answer, forwarding it when asked.

        Parameters
        ----------
        answer : object
            What the clause returned, which may be a forwarding request.
        context : ClauseContext
            The clause's runtime context, carrying the request it was
            answering and the stack outside the handler.

        Returns
        -------
        object
            The value the clause ultimately produced.

        Raises
        ------
        UnhandledEffectError
            If a forward finds no outer handler.
        """
        if not isinstance(answer, ClauseComputation):
            return answer
        env = Scope.of(context._environment).extend(answer.bindings)
        delimiter = _DelimiterFrame()
        stack = [*context._outer_stack, delimiter]
        return self._evaluate_delimited(
            answer.computation,
            env,
            stack,
            context._outer_stack,
            context._resumption_path,
            delimiter,
        )

    def _evaluate_delimited(
        self,
        computation: Computation,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        protected: tuple[_Frame, ...],
        resumption_path: tuple[int, ...],
        delimiter: _DelimiterFrame,
    ) -> object:
        """Evaluate a local computation and finalize only frames it installs.

        Parameters
        ----------
        computation : Computation
            The body to run.
        environment : Scope[Local, HeldValue]
            Values in scope.
        stack : list[_Frame]
            The stack to run against, ending in a delimiter.
        protected : tuple[_Frame, ...]
            Frames the body borrows rather than owns, which must survive
            when it finishes.
        resumption_path : tuple[int, ...]
            The current resumption address.
        delimiter : _DelimiterFrame
            The delimiter ending ``stack``, which this evaluation returns
            at, whether the value arrives by unwinding or by ordinary
            popping.

        Returns
        -------
        object
            What the body produced. The delimiter stops normal completion from consuming
            the continuation outside the handled expression, which is what makes these
            deep handlers rather than shallow ones.

        Raises
        ------
        _HostUnwind
            If the unwind is addressed to another delimiter.
        _HoleNeededInHost
            If evaluating the body needs to inspect an open hole.
        """
        try:
            return self._run(
                computation, environment, stack, resumption_path, delimiter
            )
        except _HostUnwind as unwind:
            if unwind.delimiter is not delimiter:
                raise
            return unwind.value
        except _HoleNeeded as needed:
            raise _HoleNeededInHost(needed.closure) from None
        finally:
            self._drop_local_handlers(tuple(stack), protected)

    def _validate_duplicable_capture(
        self,
        environment: Mapping[Local, object],
        stack: tuple[_Frame, ...],
    ) -> None:
        """Refuse a multi-shot capture of a value that cannot be copied.

        Parameters
        ----------
        environment : Mapping[Local, object]
            Values the continuation closed over.
        stack : tuple[_Frame, ...]
            The frames a multi-shot resumption would copy.

        Raises
        ------
        NonDuplicableContinuationError
            If a captured local, handler, or handler parameter is not marked
            duplicable. Copying it would give two
            shots a shared mutable value, which is a data race rather than two
            independent continuations.
        """
        for local, value in environment.items():
            if not self._duplicable_value(value):
                raise NonDuplicableContinuationError(
                    f"unrestricted resumption captures nonduplicable local {local.name!r}"
                    f"{self._captured_resource(value)}"
                )
        for frame in stack:
            # Returning through a call only restores its caller's environment.
            # A pending bind actually reads its own environment for the suffix.
            if isinstance(frame, _BindFrame):
                self._check_pending_bind_capture(frame)
            if isinstance(frame, _TraverseFrame):
                self._check_pending_traversal_capture(frame)
            if isinstance(frame, _LoopFrame):
                self._check_pending_loop_capture(frame)
            if (
                isinstance(frame, _HandlerFrame)
                and not frame.handler.duplicable_context
            ):
                raise NonDuplicableContinuationError(
                    "unrestricted resumption captures nonduplicable handler "
                    f"{frame.handler.definition.name!r}"
                )
            if isinstance(frame, _HandlerFrame):
                for local, value in zip(
                    frame.definition.parameters, frame.arguments, strict=True
                ):
                    if not self._duplicable_value(value):
                        raise NonDuplicableContinuationError(
                            f"unrestricted resumption captures nonduplicable "
                            f"parameter {local.name!r} of handler "
                            f"{frame.definition.name!r}{self._captured_resource(value)}"
                        )

    def _check_pending_traversal_capture(self, frame: _TraverseFrame) -> None:
        """Refuse nonduplicable values a copied traversal still holds.

        Parameters
        ----------
        frame
            The traversal whose run at the current index is suspended at
            the request: it holds the results of the earlier runs, and runs
            its body again at every later index in its environment.

        Raises
        ------
        NonDuplicableContinuationError
            If an earlier result, or a binding the body reads, is not
            duplicable.
        """
        for value in frame.results:
            if not self._duplicable_value(value):
                raise NonDuplicableContinuationError(
                    "unrestricted resumption captures a nonduplicable result "
                    "of a traversal"
                    f"{self._captured_resource(value)}"
                )
        for local in self._pending_bind_reads(frame.traversal.body):
            value = frame.environment.get(local)
            if local != frame.traversal.binder and not self._duplicable_value(value):
                raise NonDuplicableContinuationError(
                    f"unrestricted resumption captures nonduplicable local "
                    f"{local.name!r} in a pending traversal"
                    f"{self._captured_resource(value)}"
                )

    def _check_pending_loop_capture(self, frame: _LoopFrame) -> None:
        """Refuse nonduplicable values a copied loop still holds.

        Parameters
        ----------
        frame
            The loop whose run at the current index is suspended at the
            request: it holds the states of the earlier runs, and runs its
            body again at every later index in its environment.

        Raises
        ------
        NonDuplicableContinuationError
            If a collected state, or a binding the body reads, is not
            duplicable.
        """
        for value in frame.states:
            if not self._duplicable_value(value):
                raise NonDuplicableContinuationError(
                    "unrestricted resumption captures a nonduplicable state of a loop"
                    f"{self._captured_resource(value)}"
                )
        for local in self._pending_bind_reads(frame.loop.body):
            value = frame.environment.get(local)
            if local not in frame.loop.binders and not self._duplicable_value(value):
                raise NonDuplicableContinuationError(
                    f"unrestricted resumption captures nonduplicable local "
                    f"{local.name!r} in a pending loop"
                    f"{self._captured_resource(value)}"
                )

    def _check_pending_bind_capture(self, frame: _BindFrame) -> None:
        """Refuse nonduplicable locals read by a copied pending computation.

        Parameters
        ----------
        frame
            The bind whose first computation is suspended at the request.
            Its second computation receives a fresh value for its binder.

        Raises
        ------
        NonDuplicableContinuationError
            If the deferred computation can read a nonduplicable binding
            from the frame's environment. Lexical shadowing drops that binding
            from the candidate reads for the shadowing scope.
        """
        key = id(frame.then)
        cached = self._bind_reads.get(key)
        if cached is None:
            reads = self._pending_bind_reads(frame.then)
            if len(self._bind_reads) == 512:
                self._bind_reads.popitem(last=False)
            # Retain the immutable term so its identity cannot be reused.
            self._bind_reads[key] = (frame.then, reads)
        else:
            reads = cached[1]
            self._bind_reads.move_to_end(key)
        for local in reads:
            value = frame.environment.get(local)
            if local != frame.binder and not self._duplicable_value(value):
                raise NonDuplicableContinuationError(
                    f"unrestricted resumption captures nonduplicable local "
                    f"{local.name!r} in a pending bind"
                    f"{self._captured_resource(value)}"
                )

    @staticmethod
    def _pending_bind_reads(suffix: Computation) -> tuple[Local, ...]:
        """Find free locals of the suffix in structural visit order.

        Parameters
        ----------
        suffix
            The immutable checked continuation after a pending bind.

        Returns
        -------
        tuple of Local
            The free reads in the live literal branches and the possible
            dynamic branches. The caller excludes the pending bind's
            own binder and checks the values in the current environment.
        """
        reads: dict[Local, None] = {}
        pending: list[tuple[object, frozenset[Local]]] = [(suffix, frozenset())]
        while pending:
            term, shadowed = pending.pop()
            if isinstance(term, Var):
                if term.local not in shadowed:
                    reads[term.local] = None
            elif (
                isinstance(term, If | ConditionalValue)
                and isinstance(term.condition, LiteralValue)
                and type(term.condition.value) is bool
            ):
                pending.append(
                    (term.then if term.condition.value else term.otherwise, shadowed)
                )
            elif isinstance(term, Bind | Comprehension | Traverse):
                if isinstance(term, Bind):
                    pending.append((term.first, shadowed))
                    body = term.then
                else:
                    body = term.body
                pending.append((body, shadowed | {term.binder}))
            elif isinstance(term, IndexFold | IndexScan | Loop):
                pending.append((term.initial, shadowed))
                pending.append((term.body, shadowed.union(term.binders)))
            elif isinstance(term, CaseBranch):
                pending.append((term.body, shadowed.union(term.fields)))
            elif isinstance(term, LetValue):
                for binding in term.bindings:
                    pending.append((binding.value, shadowed))
                    shadowed = shadowed | {binding.binder}
                pending.append((term.body, shadowed))
            else:
                pending.extend((child, shadowed) for child in _children(term))
        return tuple(reads)

    def _captured_resource(self, value: object) -> str:
        """Name the first nonduplicable closure binding in a refused value.

        Parameters
        ----------
        value : object
            An already refused value, possibly an aggregate of closures.

        Returns
        -------
        str
            A description of the binding path, empty for a direct resource.
        """
        if isinstance(value, RuntimeClosure):
            for local, item in _closure_captures(value):
                if not self._duplicable_value(item):
                    return f" closing over local {local.name!r}{self._captured_resource(item)}"
        else:
            for item in _immutable_parts(value) or ():
                if not self._duplicable_value(item):
                    return self._captured_resource(item)
        return ""

    def _duplicable_value(self, value: object) -> bool:
        """Whether one captured value may be copied for another shot.

        Parameters
        ----------
        value : object
            The captured value.

        Returns
        -------
        bool
            True when the value is a scalar or a tensor, which the machine
            never mutates, an immutable aggregate (a tuple, set, constructor
            value, record, variant, closure or law value) whose parts are
            all duplicable, or an attachment explicitly marked duplicable. Duplicability is asserted
            rather than inferred, because `copy.copy` succeeding says nothing
            about whether copying is sound.
        """
        if value is None or isinstance(
            value,
            (
                bool,
                int,
                float,
                str,
                bytes,
                torch.Tensor,
                _CallActivation,
                DynamicAddressFrame,
            ),
        ):
            return True
        parts = _immutable_parts(value)
        if parts is not None:
            return all(self._duplicable_value(item) for item in parts)
        return any(
            binding.value is value and binding.duplicable
            for binding in self.attachments.values.values()
        )

    def _fork_stack(self, stack: tuple[_Frame, ...], *, owner: object) -> list[_Frame]:
        """Copy a run of frames for an independent continuation.

        Parameters
        ----------
        stack : tuple[_Frame, ...]
            The frames to fork.
        owner : object
            Identity of the multi-shot resumption whose seed or shot this is.

        Returns
        -------
        tuple[_Frame, ...]
            The forked frames.

        Raises
        ------
        NonDuplicableContinuationError
            If a frame holds a value that cannot be copied.
        """
        result: list[_Frame] = []
        try:
            for frame in stack:
                if not isinstance(frame, _HandlerFrame):
                    if isinstance(frame, _ClauseFrame):
                        # A seed and its shots all alias the same clause token.
                        token = frame.resumption
                        if isinstance(token.grade, ResumptionInterval):
                            raise NonDuplicableContinuationError(
                                "resumption interval cannot share a pending token"
                            )
                        previous = token._sharing_owner
                        token._sharing_owner = (
                            owner
                            if previous is None or previous is owner
                            else _COMPETING_CLAUSE_OWNERS
                        )
                    result.append(frame)
                    continue
                clone = frame.handler
                if frame.handler.fork_context is not None:
                    clone = frame.handler.fork_context(frame.handler)
                    if clone is frame.handler and frame.handler.mutable_context:
                        raise InvalidHandlerError(
                            f"fork_context for {frame.handler.definition.name!r} "
                            "returned the live mutable handler"
                        )
                    clone_lifecycle = _HandlerLifecycle(handler=clone)
                    try:
                        if clone.definition != frame.handler.definition:
                            raise InvalidHandlerError(
                                f"fork_context for "
                                f"{frame.handler.definition.name!r} changed its "
                                "checked definition"
                            )
                        if clone.mutable_context and clone.fork_context is None:
                            raise InvalidHandlerError(
                                f"forked handler {clone.definition.name!r} "
                                "cannot be forked again"
                            )
                    except BaseException:
                        clone_lifecycle.drop()
                        raise
                else:
                    clone_lifecycle = _HandlerLifecycle(handler=clone)
                result.append(
                    _HandlerFrame(
                        instance=frame.instance,
                        lifecycle=clone_lifecycle,
                        definition=frame.definition,
                        environment=frame.environment,
                        arguments=frame.arguments,
                        return_address=frame.return_address,
                    )
                )
        except BaseException:
            self._drop_stack(tuple(result))
            raise
        return result

    @staticmethod
    def _install_handler(prototype: RuntimeHandler) -> _HandlerLifecycle:
        """Allocate one runtime context for a dynamic Handle installation.

        A handler with a context factory gets a fresh instance per
        installation, so two `handle` expressions over one declaration do
        not share state. One without is installed as it stands.

        Parameters
        ----------
        prototype : RuntimeHandler
            The attached handler, or the factory that makes one.

        Returns
        -------
        _HandlerLifecycle
            The installed handler paired with its finalization state, so
            it is exited or dropped exactly once.

        Raises
        ------
        InvalidHandlerError
            If a context factory returned a handler for a different
            checked definition, or if a handler holding mutable state was
            installed without a factory. The second is the one that
            matters: sharing one mutable handler between two
            installations would let them see each other's state.

        Notes
        -----
        A failure here drops the lifecycle before propagating, so a
        handler whose entry hook raised is still finalized rather than
        left half-installed.
        """
        handler = (
            prototype.context_factory()
            if prototype.context_factory is not None
            else prototype
        )
        lifecycle = _HandlerLifecycle(handler=handler)
        try:
            if handler.definition != prototype.definition:
                raise InvalidHandlerError(
                    f"context factory for {prototype.definition.name!r} "
                    "changed its checked definition"
                )
            if handler is prototype and prototype.mutable_context:
                raise InvalidHandlerError(
                    f"mutable handler {prototype.definition.name!r} needs a "
                    "per-installation context_factory"
                )
            if handler.on_enter is not None:
                handler.on_enter()
        except BaseException:
            lifecycle.drop()
            raise
        return lifecycle

    @staticmethod
    def _instantiate_handler_definition(
        definition: HandlerDef,
        arguments: tuple[StaticArgument, ...],
    ) -> HandlerDef:
        """Apply one structural handler telescope at its dynamic installation.

        Parameters
        ----------
        definition : HandlerDef
            The declared handler.
        arguments : tuple[StaticArgument, ...]
            Static arguments supplied where it is installed.

        Returns
        -------
        HandlerDef
            The handler with its interface, input, output, introduced
            row, parameters, clause parameters and bodies, and return clause
            substituted, so the bodies run at the types this installation
            uses.

        Raises
        ------
        InvalidHandlerError
            If the arguments do not saturate the telescope, or are
            ill-kinded.
        """
        try:
            return instantiate_handler(definition, arguments)
        except (TypeError, ValueError) as error:
            raise InvalidHandlerError(
                f"invalid static arguments for handler {definition.name!r}: {error}"
            ) from error

    @staticmethod
    def _drop_local_handlers(
        candidates: tuple[_Frame, ...],
        protected: tuple[_Frame, ...],
    ) -> None:
        """Drop candidate handler frames except explicitly borrowed lifecycles.

        A forwarded or resumed continuation borrows frames it did not
        install, and those must outlive this unwind. Comparing lifecycle
        identity rather than frame equality is what distinguishes a
        borrowed frame from a structurally identical one this clause owns.

        Parameters
        ----------
        candidates : tuple[_Frame, ...]
            Frames being unwound.
        protected : tuple[_Frame, ...]
            Frames whose lifecycles are borrowed and must not be dropped.
        """
        protected_lifecycles = {
            id(frame.lifecycle)
            for frame in protected
            if isinstance(frame, _HandlerFrame)
        }
        Evaluator._drop_stack(
            tuple(
                frame
                for frame in candidates
                if not isinstance(frame, _HandlerFrame)
                or id(frame.lifecycle) not in protected_lifecycles
            )
        )

    @staticmethod
    def _drop_stack(
        stack: tuple[_Frame, ...],
        *,
        abandon_owned_clauses: bool = False,
        terminal_owner: object | None = None,
    ) -> None:
        """Finalize each captured handler context once, inner-first.

        Inner-first because a handler installed later may depend on one
        installed earlier, so it has to finish first. Every frame is
        attempted even if an earlier finalizer raised, and the first
        failure is re-raised afterwards, so one failing handler cannot
        leave the rest un-finalized.

        Parameters
        ----------
        stack : tuple[_Frame, ...]
            The frames to finalize.
        abandon_owned_clauses : bool
            Follow owned continuation edges of suspended unique clauses.
        terminal_owner : object or None
            Drop any direct shared clause capture that only this retired
            multi-shot owner could still reach.

        Raises
        ------
        BaseException
            The first failure any finalizer raised, after all have run.
        """
        pending: list[BaseException] = []
        levels = [reversed(stack)]
        while levels:
            frame = next(levels[-1], None)
            if frame is None:
                levels.pop()
            elif isinstance(frame, _HandlerFrame):
                try:
                    frame.lifecycle.drop()
                except BaseException as error:
                    pending.append(error)
            elif isinstance(frame, _ClauseFrame) and (
                abandon_owned_clauses or terminal_owner is not None
            ):
                owner = terminal_owner if len(levels) == 1 else None
                captured = frame.resumption._take_abandoned_capture(owner)
                if captured:
                    levels.append(reversed(captured))
        if pending:
            raise pending[0]


class Suspension(QiecModel):
    """The state of a run stopped at a step that needs an open hole.

    The step has not run, so continuing the state after the hole is filled
    replays exactly that step. A suspension is a one-shot continuation: its
    frames own live handler state, so it resumes once.

    Parameters
    ----------
    evaluator
        The evaluator that stopped, which alone can continue it.
    current
        The step that needs the hole.
    environment
        The bindings in scope at that step.
    stack
        The frame stack beneath it.
    resumption_path
        The resumption address in force.
    """

    evaluator: Evaluator = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    current: Computation | _Returned = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    environment: Mapping[Local, HeldValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    stack: tuple[_Frame, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    resumption_path: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class Indeterminate(QiecModel):
    """The result of a run that depends on a hole with no filling.

    A run around holes produces one of two indeterminate results. If a
    step had to inspect an open hole, the run stopped there: ``needed`` is
    that hole's closure and ``suspension`` continues the run after a
    filling. If the run finished but its value holds open holes (a hole
    returned, or stored in a field), ``value`` is that partial value and
    ``closures`` lists its open holes; filling them settles the value.

    Parameters
    ----------
    value
        The partial value, or None when the run stopped before finishing.
    needed
        The closure of the hole the run stopped on, if it stopped.
    closures
        Every open hole closure the result depends on, in the order met.
    suspension
        The suspended machine, when the run stopped where the evaluator can
        continue it; None for a finished run or for a hole needed inside a
        foreign handler clause.
    """

    value: HeldValue = dx.field(default=None, opaque=True, extras=OPAQUE_BY_IDENTITY)
    needed: HoleClosure | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    closures: tuple[HoleClosure, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    suspension: Suspension | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def holes(self) -> tuple[str, ...]:
        """The names of the open holes the result depends on.

        Returns
        -------
        tuple[str, ...]
            Each name once, in the order met.
        """
        return tuple(dict.fromkeys(closure.hole.name for closure in self.closures))


__all__ = [
    "AttachmentBinding",
    "ClauseComputation",
    "ClauseContext",
    "ContinuationFrame",
    "EvaluationError",
    "EvaluationTraceHook",
    "Evaluator",
    "Forward",
    "FuelExhaustedError",
    "HandlerManifest",
    "HoleClosure",
    "Indeterminate",
    "InvalidHandlerError",
    "UnusedObservationsError",
    "MissingAttachmentError",
    "NonDuplicableContinuationError",
    "OperationClause",
    "ResponseHook",
    "Resumption",
    "ResumptionUsageError",
    "ReturnClause",
    "RuntimeAttachments",
    "RuntimeClause",
    "RuntimeClosure",
    "RuntimeConstructor",
    "RuntimeRecord",
    "RuntimeVariant",
    "RuntimeInjection",
    "RuntimeHandler",
    "RuntimeRequest",
    "RuntimeTypeMismatch",
    "RuntimeValidator",
    "Suspension",
    "TailResume",
    "UnhandledEffectError",
    "UnknownComputationError",
]
