"""Static discharge of authored handlers.

Discharge rewrites a checked computation to an equal one that installs no
handler. It evaluates the term with the reference machine's own rules and
symbolic values: a ``handle`` is a frame of an explicit continuation, a
request finds the innermost frame of its instance, the frame's clause body
runs with the continuation between the request and the frame captured, and
``resume`` puts the captured continuation back with the parameters it names.
A value that a step computes is bound under a fresh name in the rewritten
term, a request no frame answers stays a request, and an ``if`` whose
condition is not a literal stays an ``if`` over the rewritten branches, which
meet again where both reach one continuation.

The four resumption grades are one rule. A clause that resumes twice puts its
captured continuation back twice, and one that never resumes drops it.
Surviving direct requests record the shot labels of the copied continuations
that reach them and the ancestry of the linear operation clauses they
run in. A surviving request inside a discharged shot keeps the computation
on the reference machine if its operation has a checked unrestricted
clause. A residual effectful call in a discharged clause keeps its
reference continuation. A linear clause with effects can record the
source sites of captured acyclic calls.

The result depends on no target and no runtime. The compiled runtime, the
transpile planner, the static targets' projection, and the capability analysis
read it, so a handler is discharged for all of them or for none.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from functools import cached_property
from graphlib import CycleError, TopologicalSorter
from typing import Literal, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, HeldValue
from quivers.qiec.elimination import first_order_module
from quivers.qiec._models import QiecModel
from quivers.qiec.canonical import sampled_element, tensor_shape, tensor_type
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.declarations import ConstructorDecl
from quivers.qiec.effects import (
    EMPTY_ROW,
    EffectDef,
    EffectRequest,
    HandlerClauseDef,
    HandlerDef,
    OperationDef,
    ResumptionGrade,
    _has_resumption_interval,
)
from quivers.qiec.evidence import BranchGiven, Reflexivity
from quivers.qiec.evidence_passing import EvidencePassing, pass_evidence
from quivers.qiec.handler_carriers import _handler_obstacle
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    DynamicAddressFrame,
    EffectInstanceId,
    HandlerId,
    OperationId,
    SiteId,
    SourceOrigin,
    StaticScopeId,
    StaticVariableId,
    TypeId,
    _CLAUSE_SCOPE,
    _clause_address,
)
from quivers.qiec.module import (
    NamedComputation,
    QiecModule,
    _WeakenedComputation,
    _children,
    _infer_named_body,
    _return_observes_address,
    _strict_closed_subrow,
    validate_module,
)
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.state_specialization import (
    StateSpecializationUnsupported,
    _specialize_state,
)
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_computation,
    substitute_type,
)
from quivers.qiec.terms import (
    ApplyPure,
    AttachmentRef,
    Bind,
    Call,
    CallAddress,
    Case,
    CaseBranch,
    CaseMotive,
    Comprehension,
    Computation,
    ConditionalValue,
    ConstructorValue,
    EvidenceValue,
    Gather,
    Handle,
    HandlerClauseAddress,
    HandlerReturnAddress,
    If,
    InstanceAddress,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    Mask,
    Loop,
    Traverse,
    NewInstance,
    Perform,
    PrimitiveApplication,
    Projection,
    Resume,
    Return,
    ParameterName,
    SiteValue,
    TensorValue,
    TransportValue,
    TupleValue,
    Value,
    Var,
    WithTraceAddresses,
    _CALL_ADDRESS,
    _INSTANCE_ADDRESS,
    _RETURN_ADDRESS,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    UNIT,
    EffectVariable,
    IndexVariable,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    product_type,
)

DISCHARGE_STATEMENTS = 2048
"""The most statements a discharged computation may have.

A clause that resumes ``m`` times copies the rest of the computation ``m``
times, so ``n`` such requests in sequence yield ``m ** n`` copies, and a
conditional whose branches differ in ``k`` values is stated ``k`` times. A
computation past this bound is left as it is.
"""

DISCHARGE_STEPS = 65_536
"""The most reduction steps one computation's discharge may take.

Discharge reduces a term without entering a recursive call, so it terminates.
The bound stops a reduction whose copies produce no statement of their own.
"""

type ObstacleKind = Literal[
    "foreign",
    "forwarding",
    "recursion",
    "case",
    "growth",
    "address",
    "resumption-grade",
    "iteration",
    "tunnel",
]
"""What stops a handler from being discharged."""


class DischargeObstacle(QiecModel):
    """Why a computation's handlers are not discharged.

    Parameters
    ----------
    computation
        The computation left as it is.
    kind
        ``"foreign"`` for a handler a runtime provider implements,
        ``"forwarding"`` for a request whose handler has no clause for it
        and which no outer handler of the computation answers,
        ``"recursion"`` for a recursive call that makes handled requests,
        ``"case"`` for a case analysis on a value known only at run time
        whose branches do not meet in one continuation, ``"growth"`` for a
        rewriting past the size bounds, and ``"address"`` when a surviving
        operation can open a runtime shot inside one being discharged, a
        residual effectful call needs its original clause scope, or a shared
        resumption needs its original counter for a surviving address.
        ``"resumption-grade"`` means discharge cannot preserve a clause's
        usage check or the runtime's copy permission. Several shots can
        reach the same unspent one-shot token, and a captured opaque
        sampleable can require permission to copy. ``"tunnel"`` is a mask
        whose skipped handler is not compiled by evidence passing.
    reason
        The obstacle as a clause naming the handler and the clause, to
        follow "the computation".
    origin
        Where the obstacle is written, when the term records it.
    """

    computation: str
    kind: ObstacleKind = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    reason: str
    origin: SourceOrigin | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )


class DischargeRewrite(QiecModel):
    """A rewrite actually selected for a checked source computation.

    Parameters
    ----------
    computation : ComputationId
        The computation whose body was replaced.
    method : {"handler-discharge", "recursive-state", "evidence-passing"}
        The checked transformation that replaced the body.
        ``"evidence-passing"`` compiles tail-resumptive handlers to inlined
        clause code (`quivers.qiec.evidence_passing`).
    companions : tuple[ComputationId, ...]
        First-order computations added by the recursive-state transformation,
        or callees specialized to evidence. Companions can also represent
        acyclic calls or shared pure transitions.
    """

    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    method: Literal["handler-discharge", "recursive-state", "evidence-passing"]
    companions: tuple[ComputationId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class DischargedModule(QiecModel):
    """A module whose computations install no handler that can be discharged.

    Parameters
    ----------
    module
        The module with every dischargeable computation's body rewritten.
        A computation keeps its declared type, whose row may name an
        instance the rewritten body no longer requests.
    obstacles
        One obstacle per computation whose handlers remain.
    rewrites
        The checked rewrites actually applied, in source order.
    """

    module: QiecModule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    obstacles: tuple[DischargeObstacle, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    rewrites: tuple[DischargeRewrite, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def obstacle(self, computation: str) -> DischargeObstacle | None:
        """Why a computation's handlers remain.

        Parameters
        ----------
        computation : str
            The computation's name.

        Returns
        -------
        DischargeObstacle or None
            The obstacle, or ``None`` when the computation installs no
            handler after discharge.
        """
        return next(
            (item for item in self.obstacles if item.computation == computation), None
        )

    def requester(self, request: EffectRequest) -> str | None:
        """The handler clause a request is written in.

        Parameters
        ----------
        request : EffectRequest
            A request of a discharged body.

        Returns
        -------
        str or None
            ``clause `op` of handler `h```, or ``None`` when the request is
            not written in a clause.
        """
        names = {
            operation.id: operation.name
            for effect in self.module.effects
            for operation in effect.operations
        }
        for handler in self.module.handlers:
            for clause, made in clause_requests(handler, names):
                if made.origin.static_site == request.origin.static_site:
                    return clause
        return None


class _Undischarged(Exception):
    """An obstacle met while discharging one computation.

    Parameters
    ----------
    kind : ObstacleKind
        The obstacle's kind.
    reason : str
        The obstacle's clause.
    origin : SourceOrigin or None
        Where it is written.
    """

    def __init__(
        self, kind: ObstacleKind, reason: str, origin: SourceOrigin | None
    ) -> None:
        super().__init__(reason)
        self.kind: ObstacleKind = kind
        self.reason = reason
        self.origin = origin


type _Environment = Mapping[str, Value]
"""The value each local of a body stands for, by name."""

type _Statements = tuple[tuple[Local, Computation], ...]
"""Statements of a rewritten term: each binder and what it binds."""

type _ClausePath = tuple[DynamicAddressFrame | HandlerClauseAddress, ...]
"""The fixed and deferred components of an operation-clause path."""


class _Frame(QiecModel):
    """One frame of the symbolic continuation.

    Frames compare by identity, so two continuations are one exactly when
    they hold the same frames.
    """

    __slots__ = ()


class _BindFrame(_Frame):
    """A continuation awaiting the first half of a bind.

    Parameters
    ----------
    binder
        The local the awaited value is bound to.
    then
        The computation run once the value arrives.
    environment
        The values ``then`` is read under.
    """

    binder: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    then: Computation = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    environment: _Environment = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class _HandlerFrame(_Frame):
    """An installed handler.

    Parameters
    ----------
    serial
        The installation's ordinal, shared by the frames that carry it at
        other parameter values.
    instance
        The effect instance handled.
    handler
        The handler's declaration.
    statics
        The declaration's telescope at this installation.
    arguments
        The current values of the handler's parameters.
    return_address
        The allocated trace address of its authored return clause.
    """

    serial: int
    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    statics: StaticSubstitution = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    arguments: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    return_address: Var | None = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def carrying(self, arguments: tuple[Value, ...]) -> _HandlerFrame:
        """This installation with its parameters at other values.

        Parameters
        ----------
        arguments : tuple[Value, ...]
            One value per parameter.

        Returns
        -------
        _HandlerFrame
            The frame.
        """
        return _HandlerFrame(
            serial=self.serial,
            instance=self.instance,
            handler=self.handler,
            statics=self.statics,
            arguments=arguments,
            return_address=self.return_address,
        )


class _ClauseFrame(_Frame):
    """A running clause body, standing where its handler stood.

    Parameters
    ----------
    captured
        The continuation from the request to the handler, the handler's
        frame last.
    origin
        The request that entered this clause.
    answer
        The type the clause answers.
    serial
        The identity of this invocation, shared by its frames at different
        shot counts.
    grade
        The clause's declared resumption grade.
    resumptions
        The shot path at the handled request.
    outside_resumptions
        The shot path outside the captured continuation.
    next_shot
        The number of preceding invocations for a one-shot or addressed
        multi-shot clause. It also gives the next ordinal for a shot.
    shared_by_shots
        Whether another multi-shot clause can share this live token.
        Separate symbolic copies cannot establish its next shot ordinal.
    clause_path
        The active clause ancestry in the clause body.
    captured_clauses
        The clause ancestry outside the captured continuation.
    """

    captured: tuple[_Frame, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    answer: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    serial: int
    grade: ResumptionGrade = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    resumptions: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    outside_resumptions: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    next_shot: int = 0
    shared_by_shots: bool = False
    clause_path: _ClausePath = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    captured_clauses: _ClausePath = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _ShotFrame(_Frame):
    """Restore the surrounding shot path when a resumed continuation returns.

    Parameters
    ----------
    resumptions
        The surrounding shot path.
    clause_path
        The clause ancestry outside the captured continuation.
    """

    resumptions: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    clause_path: _ClausePath = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _CallFrame(_Frame):
    """An entered computation.

    Parameters
    ----------
    callee
        The computation's identity.
    result
        The call's result type.
    origin
        The static site of the call.
    address
        The binding holding the runtime call address.
    previous_address
        The address of the caller this tail call replaced, if any.
    """

    callee: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    address: Var = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    previous_address: Var | None = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _InstanceAddressFrame(_Frame):
    """A local instance's scope while its body runs.

    Parameters
    ----------
    address
        The binding holding the runtime instance address.
    """

    address: Var = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _HandlerReturnFrame(_Frame):
    """The trace scope during an authored return clause.

    Parameters
    ----------
    address
        The binding holding the handler's return activation.
    """

    address: Var = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _JoinFrame(_Frame):
    """A point at which the branches of a conditional may meet.

    One stands at the end of each conditional and one around each installed
    handler, where the branches meet that a clause leaves.

    Parameters
    ----------
    serial
        The join's ordinal.
    """

    serial: int


class _Arrival(QiecModel):
    """A path that ended in a value.

    Parameters
    ----------
    join
        The join the value arrived at, or ``None`` at the computation's end.
    statements
        The statements the path made.
    value
        The value.
    stack
        The continuation beyond the join.
    resumptions
        The active shot path at the join.
    resumed
        Whether the path left the conditional by a ``resume`` in tail
        position of its clause, so that the value returns to the resumed
        continuation and the rest of the clause has nothing to do.
    """

    join: int | None
    statements: _Statements = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    stack: tuple[_Frame, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    resumptions: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    resumed: bool = False


class _Fork(QiecModel):
    """A path that ended in a conditional whose branches do not meet.

    Parameters
    ----------
    statements
        The statements made before the conditional.
    rebuild
        The conditional over its rewritten branches and the type they have.
    paths
        How each branch ended.
    duplicable
        Whether the conditional may be stated more than once.
    test_may_fail
        Whether evaluation of the scrutinee must retain its domain checks.
    pattern_locals
        Names bound by the conditional's case patterns, if any.
    """

    statements: _Statements = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    rebuild: Callable[[tuple[Computation, ...], TypeExpr], Computation] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    paths: tuple[_Arrival | _Fork, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    duplicable: bool
    test_may_fail: bool
    pattern_locals: frozenset[str] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _Difference(QiecModel):
    """A part of a value or parameter that the branches of a conditional differ in.

    Parameters
    ----------
    local
        The local standing for the conditional's result.
    values
        The part's value in each branch.
    """

    local: Local = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    values: tuple[Value, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class _Meeting(QiecModel):
    """The point at which a conditional's branches meet.

    Parameters
    ----------
    statements
        The statements up to the meeting, the conditional's included.
    value
        The value after it.
    stack
        The continuation after it.
    resumptions
        The active shot path after it.
    """

    statements: _Statements = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    value: Value = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    stack: tuple[_Frame, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    resumptions: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type _Path = _Arrival | _Fork
"""How the reduction of one term ended."""

type _State = Computation | Value
"""What a reduction continues from: a term, or a value returned to a frame."""

type _Term = (
    Value
    | LetBinding
    | Local
    | str
    | int
    | float
    | bool
    | bytes
    | None
    | tuple[_Term, ...]
)
"""A value term or one of the parts a substitution descends into."""

#: The value terms that are read in place rather than bound to a name.
_ATOMS = (Var, LiteralValue, SiteValue, ParameterName, EvidenceValue)

#: The value variants, as one runtime tuple.
_VALUES: tuple[type, ...] = tuple(
    item for item in Value.__value__.__args__ if isinstance(item, type)
)


def _operations(
    module: QiecModule,
) -> dict[OperationId, tuple[EffectDef, OperationDef]]:
    """The operations of a module's interfaces, with their interfaces.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    dict[OperationId, tuple[EffectDef, OperationDef]]
        Each operation by identity.
    """
    return {
        operation.id: (effect, operation)
        for effect in module.effects
        for operation in effect.operations
    }


def _subterms(term: Computation) -> tuple[Computation, ...]:
    """A computation and every computation nested in it.

    Parameters
    ----------
    term : Computation
        The computation.

    Returns
    -------
    tuple[Computation, ...]
        The terms, outermost first.
    """
    found: list[Computation] = []
    pending: list[Computation] = [term]
    while pending:
        item = pending.pop()
        found.append(item)
        if isinstance(item, Bind):
            pending.extend((item.then, item.first))
        elif isinstance(item, Handle):
            pending.append(item.computation)
        elif isinstance(item, If):
            pending.extend((item.otherwise, item.then))
        elif isinstance(item, Case):
            pending.extend(item.bodies)
        elif isinstance(item, NewInstance | WithTraceAddresses | Mask):
            pending.append(item.body)
    return tuple(found)


def clause_requests(
    handler: HandlerDef, names: Mapping[OperationId, str]
) -> tuple[tuple[str, EffectRequest], ...]:
    """The requests a handler's clause bodies make.

    Parameters
    ----------
    handler : HandlerDef
        The handler.
    names : Mapping[OperationId, str]
        The source name of each operation.

    Returns
    -------
    tuple[tuple[str, EffectRequest], ...]
        Each request with the clause making it, as ``clause `op` of handler
        `h``` or ``the return clause of handler `h```.
    """
    bodies: list[tuple[str, Computation | None]] = [
        (f"clause `{names[clause.operation]}`", clause.body)
        for clause in handler.clauses
    ]
    if handler.return_clause is not None:
        bodies.append(("the return clause", handler.return_clause.body))
    return tuple(
        (f"{subject} of handler `{handler.name}`", term.request)
        for subject, body in bodies
        if body is not None
        for term in _subterms(body)
        if isinstance(term, Perform)
    )


def _read(value: Value) -> frozenset[str]:
    """The names a value reads.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    frozenset[str]
        The name of every variable in it.
    """
    found: set[str] = set()
    pending: list[HeldValue] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, Var):
            found.add(item.local.name)
        elif isinstance(item, tuple):
            pending.extend(item)
        elif isinstance(item, QiecModel):
            pending.extend(getattr(item, name) for name in type(item).__field_specs__)
    return frozenset(found)


def _pending_sampleable(frame: _BindFrame, tables: _Tables) -> str | None:
    """Find an opaque resource that the bind can read after resuming.

    Parameters
    ----------
    frame : _BindFrame
        A pending bind within the selected handler's captured continuation.
    tables : _Tables
        The nominal declarations governing captured values.

    Returns
    -------
    str or None
        The name of a binding with a captured sampleable, if one can be read.
    """
    names = {
        name
        for name, value in frame.environment.items()
        if name != frame.binder.name and tables.opaque_capture(value)
    }
    if not names:
        return None
    # Checked lexical binders cannot shadow the names already in scope.
    pending: list[object] = [frame.then]
    while pending:
        term = pending.pop()
        if isinstance(term, Var) and term.local.name in names:
            return term.local.name
        if (
            isinstance(term, If | ConditionalValue)
            and isinstance(term.condition, LiteralValue)
            and type(term.condition.value) is bool
        ):
            pending.append(term.then if term.condition.value else term.otherwise)
        else:
            pending.extend(_children(term))
    return None


def _opaque_capture(
    environment: _Environment, stack: tuple[_Frame, ...], tables: _Tables
) -> str | None:
    """Find a captured sampleable whose copy permission is unresolved.

    Parameters
    ----------
    environment : _Environment
        The locals active at the reached request.
    stack : tuple[_Frame, ...]
        The owned continuation through the selected handler.
    tables : _Tables
        The nominal declarations governing captured values.

    Returns
    -------
    str or None
        The role and binding name of the first opaque sampleable found.
    """
    for name, value in environment.items():
        if tables.opaque_capture(value):
            return f"local {name!r}"
    for frame in stack:
        if isinstance(frame, _BindFrame):
            name = _pending_sampleable(frame, tables)
            if name is not None:
                return f"local {name!r} in a pending bind"
        elif isinstance(frame, _HandlerFrame):
            for parameter, value in zip(
                frame.handler.parameters, frame.arguments, strict=True
            ):
                if tables.opaque_capture(value):
                    return f"parameter {parameter.name!r} of handler {frame.handler.name!r}"
    return None


def _computation_reads(term: Computation) -> frozenset[str]:
    """The names a computation's values read, its own binders included.

    Parameters
    ----------
    term : Computation
        The computation.

    Returns
    -------
    frozenset[str]
        The name of every variable in it.
    """
    found: set[str] = set()
    for item in _subterms(term):
        if isinstance(item, Return):
            found |= _read(item.value)
        elif isinstance(item, If):
            found |= _read(item.condition)
        elif isinstance(item, Call | ApplyPure):
            for argument in item.arguments:
                found |= _read(argument)
        elif isinstance(item, Perform):
            for argument in item.request.arguments:
                found |= _read(argument)
        elif isinstance(item, Case):
            found |= _read(item.scrutinee)
        elif isinstance(item, CallAddress) and item.previous is not None:
            found |= _read(item.previous)
        elif isinstance(item, WithTraceAddresses):
            found |= frozenset(address.local.name for address in item.addresses)
            found |= frozenset(
                component.local.name
                for clause in item.clauses
                if isinstance(clause, HandlerClauseAddress)
                for component in clause.captured
                if isinstance(component, Var)
            )
            if item.previous is not None:
                found |= _read(item.previous)
    return frozenset(found)


def _is_immediate(value: Value) -> bool:
    """Check whether repeated lookup of this value can suppress no failure.

    Parameters
    ----------
    value : Value
        A checked value considered for atomization.

    Returns
    -------
    bool
        Whether the value is a lookup or a representable literal.
    """
    if not isinstance(value, LiteralValue) or not isinstance(value.value, int):
        return isinstance(value, _ATOMS)
    if value.type == INT:
        return -(1 << 63) <= value.value < (1 << 63)
    if value.type == REAL:
        try:
            float(value.value)
        except OverflowError:
            return False
    return True


def _value_may_fail(value: Value) -> bool:
    """Recognize checked values whose evaluation may fail.

    Parameters
    ----------
    value : Value
        The value in a checked runtime environment.

    Returns
    -------
    bool
        Whether evaluating the value can fail, or its totality is not known.
    """
    pending = [value]
    while pending:
        item = pending.pop()
        if _is_immediate(item):
            continue
        if isinstance(item, PrimitiveApplication):
            signature = PRIMITIVES.get(item.name)
            if signature is None or not signature.total:
                return True
            pending.extend(item.arguments)
        elif isinstance(item, TupleValue | TensorValue):
            pending.extend(item.items)
        elif isinstance(item, ConstructorValue):
            pending.extend(item.fields)
        elif isinstance(item, Projection | TransportValue):
            pending.append(item.value)
        elif isinstance(item, ConditionalValue):
            pending.extend((item.condition, item.then, item.otherwise))
        elif isinstance(item, LetValue):
            pending.append(item.body)
            pending.extend(binding.value for binding in item.bindings)
        else:
            return True
    return False


def _checks_definedness(term: Computation) -> bool:
    """Check whether eliminating a statement can suppress a value failure.

    Parameters
    ----------
    term : Computation
        A rewritten statement.

    Returns
    -------
    bool
        Whether the statement has a value evaluation of unproved totality.
    """
    if isinstance(term, Return):
        return _value_may_fail(term.value)
    return isinstance(term, If) and _value_may_fail(term.condition)


def _can_duplicate(term: Computation) -> bool:
    """Whether a rewritten computation can be stated once per projection.

    Parameters
    ----------
    term : Computation
        The computation.

    Returns
    -------
    bool
        True when nothing in it introduces a case scope, makes a request,
        advances a trace ordinal, or checks the domain of a value.
    """
    return not any(
        isinstance(
            item,
            ApplyPure
            | Case
            | Perform
            | Call
            | CallAddress
            | InstanceAddress
            | HandlerReturnAddress,
        )
        or _checks_definedness(item)
        for item in _subterms(term)
    )


def _size(term: Computation) -> int:
    """The number of statements of a computation.

    Parameters
    ----------
    term : Computation
        The computation.

    Returns
    -------
    int
        The number of its terms that are not sequences.
    """
    return sum(not isinstance(item, Bind) for item in _subterms(term))


def _live(statements: _Statements, reads: frozenset[str]) -> _Statements:
    """The statements a rewritten term keeps.

    A returned value can be dropped when unread and proved total. Calls,
    requests and reached value-domain checks are kept even when unread.

    Parameters
    ----------
    statements : tuple[tuple[Local, Computation], ...]
        The statements, in order.
    reads : frozenset[str]
        The names read after them.

    Returns
    -------
    tuple[tuple[Local, Computation], ...]
        The statements kept.
    """
    needed = set(reads)
    kept: list[tuple[Local, Computation]] = []
    for binder, first in reversed(statements):
        if (
            isinstance(first, Return)
            and binder.name not in needed
            and not _checks_definedness(first)
        ):
            continue
        kept.append((binder, first))
        needed |= _computation_reads(first)
    return tuple(reversed(kept))


def _sequence(statements: _Statements, tail: Computation) -> Computation:
    """A chain of statements ending in a computation.

    Parameters
    ----------
    statements : tuple[tuple[Local, Computation], ...]
        The statements, in order.
    tail : Computation
        What the chain ends in.

    Returns
    -------
    Computation
        The chain, without the values nothing reads. A chain that returns
        what its last statement binds ends in that statement.
    """
    kept = _live(statements, _computation_reads(tail))
    result = tail
    if (
        kept
        and isinstance(tail, Return)
        and isinstance(tail.value, Var)
        and tail.value.local == kept[-1][0]
    ):
        result = kept[-1][1]
        kept = kept[:-1]
    for binder, first in reversed(kept):
        result = Bind(binder=binder, first=first, then=result)
    return result


def _combined(
    outer: StaticSubstitution, inner: StaticSubstitution
) -> StaticSubstitution:
    """Two substitutions as one simultaneous substitution.

    Parameters
    ----------
    outer : StaticSubstitution
        The bindings of the enclosing telescope.
    inner : StaticSubstitution
        The bindings of the nested telescope, which shadow the enclosing
        ones of the same name.

    Returns
    -------
    StaticSubstitution
        The combined bindings.
    """
    return StaticSubstitution(
        types=tuple({**dict(outer.types), **dict(inner.types)}.items()),
        indices=tuple({**dict(outer.indices), **dict(inner.indices)}.items()),
        effects=tuple({**dict(outer.effects), **dict(inner.effects)}.items()),
    )


def _refined[NodeT: QiecModel](
    node: NodeT, rigid: Mapping[StaticVariableId, StaticArgument]
) -> NodeT:
    """A term with a case branch's rigid variables at their arguments.

    The evidence a branch grants becomes reflexivity, since both sides of
    its equality are one term once the variables are replaced.

    Parameters
    ----------
    node : NodeT
        The branch's term, or a part of it.
    rigid : Mapping[StaticVariableId, StaticArgument]
        The argument of each rigid variable.

    Returns
    -------
    NodeT
        The refined term.
    """
    return cast(NodeT, _refine(node, rigid))


def _refine(
    node: HeldValue, rigid: Mapping[StaticVariableId, StaticArgument]
) -> HeldValue:
    """Refine one node, sharing what does not change.

    Parameters
    ----------
    node : HeldValue
        A kernel record, a tuple of records, or a leaf.
    rigid : Mapping[StaticVariableId, StaticArgument]
        The argument of each rigid variable.

    Returns
    -------
    HeldValue
        The refined node.
    """
    if isinstance(node, TypeVariable | IndexVariable | EffectVariable):
        return node if node.identity is None else rigid.get(node.identity, node)
    if isinstance(node, tuple):
        return tuple(_refine(item, rigid) for item in node)
    if isinstance(node, QiecModel):
        changes: dict[str, HeldValue] = {}
        for name in type(node).__field_specs__:
            current = getattr(node, name)
            if isinstance(current, tuple | QiecModel):
                refined = _refine(current, rigid)
                if refined != current:
                    changes[name] = refined
        rewritten = node.with_(**changes) if changes else node
        if isinstance(rewritten, BranchGiven) and (
            rewritten.equality.left == rewritten.equality.right
        ):
            return Reflexivity(equality=rewritten.equality)
        return rewritten
    return node


class _Discharger:
    """The discharge of one computation.

    Parameters
    ----------
    owner : NamedComputation
        The computation.
    tables : _Tables
        The module's declarations, by identity.
    """

    def __init__(self, owner: NamedComputation, tables: _Tables) -> None:
        self.owner = owner
        self.tables = tables
        # A closed empty row cannot emit a surviving request. Keep its
        # continuation joins independent of address bookkeeping.
        self.track_shots = bool(owner.type.effects.entries) or (
            owner.type.effects.tail is not None
        )
        self.occupied = {parameter.name for parameter in owner.parameters}
        self.scopes: set[StaticScopeId] = set()
        self.tensors: dict[str, tuple[Value, ...]] = {}
        self.awaited: set[int] = set()
        self.serial = 0
        self.steps = 0
        self.statements = 0

    def body(self) -> Computation:
        """The computation's body with its handlers discharged.

        Returns
        -------
        Computation
            The rewritten body.

        Raises
        ------
        _Undischarged
            If a handler cannot be discharged.
        """
        environment: _Environment = {
            parameter.name: Var(local=parameter) for parameter in self.owner.parameters
        }
        path = self.reduce(self.owner.body, environment, (), ())
        body = self.close(path, self.owner.type.result)
        self.statements = 0
        self.count(_size(body))
        return body

    # ------------------------------------------------------------------
    # names and bounds

    def fresh(self, name: str) -> str:
        """A name the rewritten body does not bind yet.

        Parameters
        ----------
        name : str
            The preferred name.

        Returns
        -------
        str
            The name, suffixed until it is unused.
        """
        candidate = name
        suffix = 0
        while candidate in self.occupied:
            suffix += 1
            candidate = f"{name}_{suffix}"
        self.occupied.add(candidate)
        return candidate

    def ordinal(self) -> int:
        """The next ordinal of an installation or a conditional.

        Returns
        -------
        int
            The ordinal.
        """
        self.serial += 1
        return self.serial

    def count(self, statements: int) -> None:
        """Charge statements against the size bound.

        Parameters
        ----------
        statements : int
            The statements made.

        Raises
        ------
        _Undischarged
            If the rewritten body passes the bound.
        """
        self.statements += statements
        if self.statements > DISCHARGE_STATEMENTS:
            raise _Undischarged(
                "growth",
                f"has more than {DISCHARGE_STATEMENTS} statements once its "
                f"handlers are discharged, since each resumption after the first "
                f"of a clause copies the rest of the handled computation, and a "
                f"conditional is stated for each value its branches differ in",
                self.owner.origin,
            )

    # ------------------------------------------------------------------
    # values

    def value(self, term: Value, environment: _Environment) -> Value:
        """A value of a body read under an environment.

        Parameters
        ----------
        term : Value
            The value.
        environment : Mapping[str, Value]
            The value each local stands for.

        Returns
        -------
        Value
            The value over the rewritten body's names. A projection of a
            tuple is its component, and a selection from a tensor of known
            entries at a literal index is the entry.
        """
        return cast(Value, self.rewritten(term, environment))

    def rewritten(self, term: _Term, environment: _Environment) -> _Term:
        """One part of a value read under an environment.

        Parameters
        ----------
        term : _Term
            The part.
        environment : Mapping[str, Value]
            The value each local stands for.

        Returns
        -------
        _Term
            The rewritten part, the input itself where nothing changed.
        """
        if isinstance(term, Var):
            return environment[term.local.name]
        if isinstance(term, tuple):
            return tuple(self.rewritten(item, environment) for item in term)
        if isinstance(term, Comprehension):
            binder = Local(name=self.fresh(term.binder.name), type=term.binder.type)
            inner = {**environment, term.binder.name: Var(local=binder)}
            return term.with_(binder=binder, body=self.value(term.body, inner))
        if isinstance(term, LetValue):
            scope = dict(environment)
            bindings: list[LetBinding] = []
            for binding in term.bindings:
                bound = self.value(binding.value, scope)
                binder = Local(
                    name=self.fresh(binding.binder.name), type=binding.binder.type
                )
                bindings.append(LetBinding(binder=binder, value=bound))
                scope[binding.binder.name] = Var(local=binder)
            return term.with_(
                bindings=tuple(bindings), body=self.value(term.body, scope)
            )
        if isinstance(term, Projection):
            source = self.value(term.value, environment)
            if isinstance(source, TupleValue) and not any(
                _value_may_fail(item)
                for index, item in enumerate(source.items)
                if index != term.position
            ):
                return source.items[term.position]
            return term.with_(value=source)
        if isinstance(term, Gather):
            source = self.value(term.value, environment)
            index = self.value(term.index, environment)
            entry = self.entry(source, index)
            return term.with_(value=source, index=index) if entry is None else entry
        if isinstance(term, _VALUES):
            record = cast(Value, term)
            changes: dict[str, _Term] = {}
            for name in type(record).__field_specs__:
                current = getattr(record, name)
                if isinstance(current, (tuple, *_VALUES)):
                    changes[name] = self.rewritten(current, environment)
            return record.with_(**changes) if changes else record
        return term

    def entry(self, source: Value, index: Value) -> Value | None:
        """The entry of a tensor of known entries at a literal index.

        Parameters
        ----------
        source : Value
            The tensor.
        index : Value
            The index.

        Returns
        -------
        Value or None
            The entry, or ``None`` when the tensor's entries or the index
            are known only at run time.
        """
        if not isinstance(source, Var) or not isinstance(index, LiteralValue):
            return None
        entries = self.tensors.get(source.local.name)
        position = index.value
        if (
            entries is None
            or not isinstance(position, int)
            or not 0 <= position < len(entries)
        ):
            return None
        return entries[position]

    def atom(
        self, value: Value, hint: str, type_: TypeExpr
    ) -> tuple[_Statements, Value]:
        """A value as one that can be read any number of times.

        A variable, a literal, a tuple, and a constructor application are
        read in place, their components bound first where they are neither.
        Any other value is bound to a fresh name. A tensor's entries are
        bound before it, so a selection at a literal index reads the entry.

        Parameters
        ----------
        value : Value
            The value, over the rewritten body's names.
        hint : str
            The preferred name of the binding.
        type_ : TypeExpr
            The value's type.

        Returns
        -------
        tuple[tuple[tuple[Local, Computation], ...], Value]
            The bindings made, and the value reading them.
        """
        if _is_immediate(value):
            return (), value
        if isinstance(value, TupleValue):
            statements: list[tuple[Local, Computation]] = []
            items: list[Value] = []
            for item, component in zip(
                value.items,
                cast(tuple[TypeExpr, ...], _arguments(value.result_type)),
                strict=True,
            ):
                made, read = self.atom(item, hint, component)
                statements.extend(made)
                items.append(read)
            return tuple(statements), value.with_(items=tuple(items))
        if isinstance(value, ConstructorValue):
            fields = self.tables.field_types(value)
            statements = []
            items = []
            for item, component in zip(value.fields, fields, strict=True):
                made, read = self.atom(item, hint, component)
                statements.extend(made)
                items.append(read)
            return tuple(statements), value.with_(fields=tuple(items))
        statements = []
        if isinstance(value, TensorValue):
            entries: list[Value] = []
            for item in value.items:
                made, read = self.atom(item, hint, _entry_type(type_))
                statements.extend(made)
                entries.append(read)
            value = value.with_(items=tuple(entries))
        binder = Local(name=self.fresh(hint), type=type_)
        self.count(1)
        if isinstance(value, TensorValue):
            self.tensors[binder.name] = value.items
        return (*statements, (binder, Return(value=value))), Var(local=binder)

    # ------------------------------------------------------------------
    # reduction

    def reduce(  # noqa: C901, PLR0912, PLR0915
        self,
        state: _State,
        environment: _Environment,
        stack: tuple[_Frame, ...],
        resumptions: tuple[int, ...],
    ) -> _Path:
        """Reduce a term under a continuation.

        Parameters
        ----------
        state : Computation | Value
            The term, or a value over the rewritten body's names returned to
            the continuation.
        environment : Mapping[str, Value]
            The value each local of the term stands for.
        stack : tuple[_Frame, ...]
            The continuation, innermost frame first.
        resumptions : tuple[int, ...]
            The active multi-shot labels, outermost first.

        Returns
        -------
        _Path
            How the reduction ended: at the first awaited join a value
            arrives at, at the computation's end, or in a conditional whose
            branches do not meet.

        Raises
        ------
        _Undischarged
            If a handler cannot be discharged.
        """
        made: list[tuple[Local, Computation]] = []
        while True:
            self.steps += 1
            if self.steps > DISCHARGE_STEPS:
                raise _Undischarged(
                    "growth",
                    f"takes more than {DISCHARGE_STEPS} steps to discharge",
                    self.owner.origin,
                )
            if isinstance(state, _VALUES):
                value = cast(Value, state)
                if not stack:
                    return _Arrival(
                        join=None,
                        statements=tuple(made),
                        value=value,
                        stack=(),
                        resumptions=resumptions,
                    )
                frame, stack = stack[0], stack[1:]
                if isinstance(frame, _BindFrame):
                    bound, read = self.atom(value, frame.binder.name, frame.binder.type)
                    made.extend(bound)
                    environment = {**frame.environment, frame.binder.name: read}
                    state = frame.then
                elif isinstance(frame, _HandlerFrame):
                    answer = frame.handler.return_clause
                    if answer is not None:
                        bound, read = self.atom(
                            value,
                            answer.binder.name,
                            substitute_type(answer.binder.type, frame.statics),
                        )
                        made.extend(bound)
                        environment = {
                            **self.parameters(frame),
                            answer.binder.name: read,
                        }
                        if frame.return_address is not None:
                            stack = (
                                _HandlerReturnFrame(address=frame.return_address),
                                *stack,
                            )
                        state = substitute_computation(answer.body, frame.statics)
                elif isinstance(frame, _ClauseFrame):
                    if frame.grade is ResumptionGrade.LINEAR and frame.next_shot != 1:
                        raise _Undischarged(
                            "resumption-grade",
                            "can complete a grade-1 clause without invoking its resumption",
                            frame.origin,
                        )
                    resumptions = frame.outside_resumptions
                elif isinstance(frame, _ShotFrame):
                    resumptions = frame.resumptions
                elif isinstance(frame, _JoinFrame) and frame.serial in self.awaited:
                    return _Arrival(
                        join=frame.serial,
                        statements=tuple(made),
                        value=value,
                        stack=stack,
                        resumptions=resumptions,
                    )
                continue
            term = cast(Computation, state)
            if isinstance(term, Return):
                value = self.value(term.value, environment)
                if _value_may_fail(value):
                    bound, value = self.atom(value, "checked", self.accepts(stack))
                    made.extend(bound)
                state = value
            elif isinstance(term, Bind):
                stack = (
                    _BindFrame(
                        binder=term.binder, then=term.then, environment=environment
                    ),
                    *stack,
                )
                state = term.first
            elif isinstance(term, NewInstance):
                address = Local(
                    name=self.fresh("instance_address"), type=_INSTANCE_ADDRESS
                )
                made.append((address, InstanceAddress(origin=term.origin)))
                self.count(1)
                stack = (_InstanceAddressFrame(address=Var(local=address)), *stack)
                state = term.body
            elif isinstance(term, Handle):
                frame, bound = self.install(term, environment)
                made.extend(bound)
                stack = (frame, _JoinFrame(serial=self.ordinal()), *stack)
                state = term.computation
            elif isinstance(term, Call):
                entered = self.enter(term, stack)
                caller = next(
                    (frame for frame in stack if not isinstance(frame, _JoinFrame)),
                    None,
                )
                previous = caller.address if isinstance(caller, _CallFrame) else None
                if entered is None:
                    clauses = _clause_path(stack)
                    if (resumptions or clauses) and (
                        term.effects.tail is not None
                        or any(
                            entry.effect.id in self.tables.multi_shot_effects
                            for entry in term.effects.entries
                        )
                    ):
                        raise _Undischarged(
                            "address",
                            f"calls `{term.name}` within a discharged handler path, "
                            "where its residual row can leave the path and resume "
                            "its continuation more than once",
                            term.origin,
                        )
                    binder = Local(
                        name=self.fresh(_awaiting(stack, "called")),
                        type=term.result_type,
                    )
                    call: Computation = term.with_(
                        arguments=tuple(
                            self.value(item, environment) for item in term.arguments
                        )
                    )
                    if caller is not None:
                        addresses = tuple(
                            address
                            for address in _active_addresses(stack)
                            if address != previous
                        )
                        call = WithTraceAddresses(
                            addresses=addresses,
                            previous=previous,
                            body=call,
                            resumptions=resumptions,
                            clauses=clauses,
                        )
                    made.append((binder, call))
                    self.count(1 + (caller is not None))
                    state = Var(local=binder)
                    continue
                parameters, body = entered
                scope: dict[str, Value] = {}
                for parameter, argument in zip(parameters, term.arguments, strict=True):
                    bound, read = self.atom(
                        self.value(argument, environment),
                        parameter.name,
                        parameter.type,
                    )
                    made.extend(bound)
                    scope[parameter.name] = read
                address = Local(name=self.fresh("call_address"), type=_CALL_ADDRESS)
                made.append(
                    (
                        address,
                        CallAddress(
                            callee=term.callee, origin=term.origin, previous=previous
                        ),
                    )
                )
                self.count(1)
                stack = (
                    _CallFrame(
                        callee=term.callee,
                        result=term.result_type,
                        origin=term.origin,
                        address=Var(local=address),
                        previous_address=previous,
                    ),
                    *stack,
                )
                environment = scope
                state = body
            elif isinstance(term, ApplyPure):
                binder = Local(
                    name=self.fresh(_awaiting(stack, "applied")),
                    type=term.result_type,
                )
                made.append(
                    (
                        binder,
                        term.with_(
                            arguments=tuple(
                                self.value(item, environment) for item in term.arguments
                            )
                        ),
                    )
                )
                self.count(1)
                state = Var(local=binder)
            elif isinstance(term, Perform):
                request = term.request.with_(
                    arguments=tuple(
                        self.value(item, environment) for item in term.request.arguments
                    )
                )
                position = self.answering(request, stack)
                clause_path = _clause_path(stack)
                if position is None:
                    deferred = any(
                        isinstance(component, HandlerClauseAddress)
                        for component in clause_path
                    )
                    if (resumptions or deferred) and (
                        request.operation in self.tables.multi_shot_operations
                    ):
                        effect, operation = self.tables.operations[request.operation]
                        raise _Undischarged(
                            "address",
                            f"leaves `{effect.ref.name}.{operation.name}` inside "
                            "a discharged handler path, where a runtime handler "
                            "could resume its continuation more than once",
                            request.origin.origin,
                        )
                    if resumptions:
                        request = request.with_(
                            origin=request.origin.with_(
                                resumption_path=(
                                    *resumptions,
                                    *request.origin.resumption_path,
                                )
                            )
                        )
                    if clause_path and not deferred:
                        request = request.with_(
                            origin=request.origin.with_(
                                dynamic_path=(
                                    *(
                                        component
                                        for component in clause_path
                                        if isinstance(component, DynamicAddressFrame)
                                    ),
                                    *request.origin.dynamic_path,
                                )
                            )
                        )
                    binder = Local(
                        name=self.fresh(_awaiting(stack, "answer")),
                        type=request.result_type,
                    )
                    residual: Computation = Perform(request=request)
                    addresses = _active_addresses(stack)
                    if addresses or deferred:
                        residual = WithTraceAddresses(
                            addresses=addresses,
                            body=residual,
                            clauses=clause_path if deferred else (),
                        )
                    made.append((binder, residual))
                    self.count(1 + bool(addresses or deferred))
                    state = Var(local=binder)
                    continue
                answering = cast(_HandlerFrame, stack[position])
                clause = answering.handler.clause(request.operation)
                assert clause is not None
                assert isinstance(clause.grade, ResumptionGrade)
                captured = stack[: position + 1]
                if clause.grade is ResumptionGrade.UNRESTRICTED and any(
                    isinstance(frame, _ClauseFrame)
                    and frame.grade in (ResumptionGrade.AFFINE, ResumptionGrade.LINEAR)
                    and frame.next_shot == 0
                    for frame in captured
                ):
                    raise _Undischarged(
                        "resumption-grade",
                        f"captures a pending one-shot clause under the multi-shot "
                        f"handler `{answering.handler.name}`, whose shots can share its resumption",
                        request.origin.origin,
                    )
                if clause.grade is ResumptionGrade.UNRESTRICTED:
                    resource = _opaque_capture(environment, captured, self.tables)
                    if resource is not None:
                        raise _Undischarged(
                            "resumption-grade",
                            f"requires runtime copy permission for captured {resource}",
                            request.origin.origin,
                        )
                if self.track_shots and clause.grade is ResumptionGrade.UNRESTRICTED:
                    captured = tuple(
                        frame.with_(shared_by_shots=True)
                        if isinstance(frame, _ClauseFrame)
                        and frame.grade is ResumptionGrade.UNRESTRICTED
                        and not frame.shared_by_shots
                        else frame
                        for frame in captured
                    )
                if self.track_shots:
                    clause_path = (
                        *clause_path,
                        *(
                            frame
                            for frame in request.origin.dynamic_path
                            if frame.scope == _CLAUSE_SCOPE
                        ),
                    )
                    if clause.grade is ResumptionGrade.LINEAR:
                        clause_path = (
                            *clause_path,
                            _captured_clause_address(
                                request.origin.static_site, stack[:position]
                            ),
                        )
                bound, environment, state = self.clause(request, answering, clause)
                made.extend(bound)
                # Unwinding the captured frames ends at their outermost
                # path boundary. Frames outside the handler remain live.
                outside_resumptions = resumptions
                for boundary in reversed(captured):
                    if isinstance(boundary, _ShotFrame):
                        outside_resumptions = boundary.resumptions
                        break
                    if isinstance(boundary, _ClauseFrame):
                        outside_resumptions = boundary.outside_resumptions
                        break
                stack = (
                    _ClauseFrame(
                        captured=captured,
                        origin=request.origin.origin,
                        answer=substitute_type(
                            answering.handler.output_type, answering.statics
                        ),
                        serial=self.ordinal(),
                        grade=clause.grade,
                        resumptions=resumptions,
                        outside_resumptions=outside_resumptions,
                        clause_path=clause_path,
                        captured_clauses=_clause_path(stack[position + 1 :]),
                    ),
                    *stack[position + 1 :],
                )
            elif isinstance(term, Resume):
                bound, value, stack, resumptions, joins = self.resume(
                    term, environment, stack, resumptions
                )
                made.extend(bound)
                if joins:
                    return _Arrival(
                        join=joins[0],
                        statements=tuple(made),
                        value=value,
                        stack=stack,
                        resumptions=resumptions,
                        resumed=True,
                    )
                state = value
            elif isinstance(term, If):
                condition = self.value(term.condition, environment)
                if isinstance(condition, LiteralValue):
                    state = term.then if condition.value else term.otherwise
                    continue
                if _value_may_fail(condition):
                    bound, condition = self.atom(condition, "condition", BOOL)
                    made.extend(bound)
                path = self.branch(
                    tuple(made),
                    _if(condition),
                    ((term.then, environment), (term.otherwise, environment)),
                    stack,
                    resumptions,
                    duplicable=True,
                )
                if not isinstance(path, _Meeting):
                    return path
                made = list(path.statements)
                stack = path.stack
                resumptions = path.resumptions
                state = path.value
            elif isinstance(term, Case):
                scrutinee = self.value(term.scrutinee, environment)
                if isinstance(scrutinee, ConstructorValue):
                    if _value_may_fail(scrutinee):
                        bound, checked = self.atom(
                            scrutinee, "field", scrutinee.result_type
                        )
                        made.extend(bound)
                        assert isinstance(checked, ConstructorValue)
                        scrutinee = checked
                    environment, state = self.matched(term, scrutinee, environment)
                    continue
                path = self.case(
                    tuple(made), term, scrutinee, environment, stack, resumptions
                )
                if not isinstance(path, _Meeting):
                    return path
                made = list(path.statements)
                stack = path.stack
                resumptions = path.resumptions
                state = path.value
            elif isinstance(
                term,
                CallAddress
                | InstanceAddress
                | HandlerReturnAddress
                | WithTraceAddresses,
            ):
                raise _Undischarged(
                    "address",
                    "enters an already discharged region whose restored addresses "
                    "would cross a new handler boundary",
                    self.owner.origin,
                )
            elif isinstance(term, Traverse | Loop):
                raise _Undischarged(
                    "iteration",
                    "runs a computation once per element of a traverse or per "
                    "step of a loop, whose requests discharge would have to "
                    "unroll",
                    self.owner.origin,
                )
            elif isinstance(term, Mask):
                raise _Undischarged(
                    "tunnel",
                    "routes requests that reach it through an open row past a "
                    "handler that is not compiled by evidence passing",
                    self.owner.origin,
                )
            else:  # pragma: no cover - closed union
                raise TypeError(f"unknown computation term {term!r}")

    def parameters(self, frame: _HandlerFrame) -> dict[str, Value]:
        """The environment a clause body of an installed handler starts from.

        Parameters
        ----------
        frame : _HandlerFrame
            The installation.

        Returns
        -------
        dict[str, Value]
            The handler's parameters at their current values.
        """
        return {
            parameter.name: argument
            for parameter, argument in zip(
                frame.handler.parameters, frame.arguments, strict=True
            )
        }

    def install(
        self, term: Handle, environment: _Environment
    ) -> tuple[_HandlerFrame, _Statements]:
        """The frame a ``handle`` puts on the continuation.

        Parameters
        ----------
        term : Handle
            The term.
        environment : Mapping[str, Value]
            The value each local stands for.

        Returns
        -------
        tuple[_HandlerFrame, tuple[tuple[Local, Computation], ...]]
            The frame, and the statements binding its parameters' values.

        Raises
        ------
        _Undischarged
            If the handler is foreign.
        """
        handler = self.tables.handlers[term.handler]
        if _has_resumption_interval(handler):
            installed = term.computation
            origin = (
                installed.first.request.origin.origin
                if isinstance(installed, Bind) and isinstance(installed.first, Perform)
                else self.owner.origin
            )
            raise _Undischarged(
                "resumption-grade",
                "requires the native finite resumption interval runtime",
                origin,
            )
        if handler.implementation != "authored":
            clauses = " and ".join(
                f"clause `{self.tables.operations[clause.operation][1].name}`"
                for clause in handler.clauses
            )
            raise _Undischarged(
                "foreign",
                f"installs the foreign handler `{handler.name}`, whose {clauses} a "
                f"runtime provider implements",
                self.owner.origin,
            )
        statics = instantiate_telescope(handler.telescope, term.static_arguments)
        made: list[tuple[Local, Computation]] = []
        arguments: list[Value] = []
        for parameter, argument in zip(handler.parameters, term.arguments, strict=True):
            bound, read = self.atom(
                self.value(argument, environment),
                parameter.name,
                substitute_type(parameter.type, statics),
            )
            made.extend(bound)
            arguments.append(read)
        return_address = None
        if _return_observes_address(handler):
            address = Local(name=self.fresh("return_address"), type=_RETURN_ADDRESS)
            made.append((address, HandlerReturnAddress(handler=handler.id)))
            self.count(1)
            return_address = Var(local=address)
        frame = _HandlerFrame(
            serial=self.ordinal(),
            instance=term.instance,
            handler=handler,
            statics=statics,
            arguments=tuple(arguments),
            return_address=return_address,
        )
        return frame, tuple(made)

    def answering(
        self, request: EffectRequest, stack: tuple[_Frame, ...]
    ) -> int | None:
        """The frame of the continuation that answers a request.

        Parameters
        ----------
        request : EffectRequest
            The request.
        stack : tuple[_Frame, ...]
            The continuation, innermost frame first.

        Returns
        -------
        int or None
            The position of the innermost handler of the request's instance
            with a clause for its operation, or ``None`` when the
            computation handles the instance nowhere around the request.

        Raises
        ------
        _Undischarged
            If every handler of the instance forwards the request.
        """
        forwarding: HandlerDef | None = None
        for position, frame in enumerate(stack):
            if (
                not isinstance(frame, _HandlerFrame)
                or frame.instance != request.instance
            ):
                continue
            if frame.handler.clause(request.operation) is not None:
                return position
            forwarding = frame.handler
        if forwarding is None:
            return None
        operation = self.tables.operations[request.operation][1].name
        raise _Undischarged(
            "forwarding",
            f"requests `{operation}` under the handler `{forwarding.name}`, which "
            f"has no clause `{operation}` and forwards it, and no outer handler of "
            f"the computation answers it",
            request.origin.origin,
        )

    def clause(
        self, request: EffectRequest, frame: _HandlerFrame, clause: HandlerClauseDef
    ) -> tuple[_Statements, dict[str, Value], Computation]:
        """The clause body that answers a request, and what it is read under.

        Parameters
        ----------
        request : EffectRequest
            The request, over the rewritten body's names.
        frame : _HandlerFrame
            The handler that answers it.
        clause : HandlerClauseDef
            The clause answering the request.

        Returns
        -------
        tuple[tuple[tuple[Local, Computation], ...], dict[str, Value], Computation]
            The statements binding the request's arguments, the clause's
            environment, and its body at the request's static arguments.
        """
        assert clause.body is not None
        operation = self.tables.operations[request.operation][1]
        statics = _combined(
            frame.statics,
            instantiate_telescope(operation.telescope, request.static_arguments),
        )
        made: list[tuple[Local, Computation]] = []
        environment = self.parameters(frame)
        for parameter, argument in zip(
            clause.parameters, request.arguments, strict=True
        ):
            bound, read = self.atom(
                argument, parameter.name, substitute_type(parameter.type, statics)
            )
            made.extend(bound)
            environment[parameter.name] = read
        return tuple(made), environment, substitute_computation(clause.body, statics)

    def resume(
        self,
        term: Resume,
        environment: _Environment,
        stack: tuple[_Frame, ...],
        resumptions: tuple[int, ...],
    ) -> tuple[
        _Statements, Value, tuple[_Frame, ...], tuple[int, ...], tuple[int, ...]
    ]:
        """Reinstate the captured continuation and its shot path.

        Parameters
        ----------
        term : Resume
            The resumption.
        environment : Mapping[str, Value]
            The value each local of the clause stands for.
        stack : tuple[_Frame, ...]
            The continuation of the resumption.
        resumptions : tuple[int, ...]
            The active shot path in the clause.

        Returns
        -------
        tuple[tuple[tuple[Local, Computation], ...], Value, tuple[_Frame, ...], tuple[int, ...], tuple[int, ...]]
            The statements binding the parameters' values, the resumed
            value, and the captured continuation with the handler at those
            parameters. The final items are the active shot path and the
            awaited joins skipped by a tail resumption.
        Raises
        ------
        _Undischarged
            If the current path would invoke a one-shot resumption again,
            or its address would depend on a shared multi-shot counter.
        """
        position = next(
            i for i, item in enumerate(stack) if isinstance(item, _ClauseFrame)
        )
        frame = cast(_ClauseFrame, stack[position])
        if frame.shared_by_shots:
            raise _Undischarged(
                "address",
                "invokes a shared multi-shot resumption whose counter can affect a surviving request",
                term.origin,
            )
        one_shot = frame.grade in (ResumptionGrade.AFFINE, ResumptionGrade.LINEAR)
        if one_shot and frame.next_shot:
            raise _Undischarged(
                "resumption-grade",
                f"can invoke a grade-{frame.grade.value} resumption more than once",
                term.origin,
            )
        handler = cast(_HandlerFrame, frame.captured[-1])
        response = self.value(term.value, environment)
        made: list[tuple[Local, Computation]] = []
        if _value_may_fail(response):
            bound, response = self.atom(
                response, "response", self.accepts(frame.captured)
            )
            made.extend(bound)
        arguments: list[Value] = []
        for parameter, argument in zip(
            handler.handler.parameters, term.arguments, strict=True
        ):
            bound, read = self.atom(
                self.value(argument, environment),
                parameter.name,
                substitute_type(parameter.type, handler.statics),
            )
            made.extend(bound)
            arguments.append(read)
        joins, beyond = self.clause_end(stack)
        restored = frame.outside_resumptions
        shot_path = frame.resumptions
        multiple = self.track_shots and frame.grade is ResumptionGrade.UNRESTRICTED
        if multiple:
            shot_path = (*shot_path, frame.next_shot)
        if beyond is stack:
            if one_shot or multiple:
                # The enclosing clause keeps the count after this invocation.
                # Sibling alternatives retain the count they were given.
                beyond = (
                    *stack[:position],
                    frame.with_(next_shot=frame.next_shot + 1),
                    *stack[position + 1 :],
                )
            beyond = (_JoinFrame(serial=self.ordinal()), *beyond)
            restored = resumptions
        if self.track_shots:
            beyond = (
                _ShotFrame(resumptions=restored, clause_path=frame.captured_clauses),
                *beyond,
            )
        return (
            tuple(made),
            response,
            (*frame.captured[:-1], handler.carrying(tuple(arguments)), *beyond),
            shot_path,
            joins,
        )

    def clause_end(
        self, stack: tuple[_Frame, ...]
    ) -> tuple[tuple[int, ...], tuple[_Frame, ...]]:
        """What follows a resumption once its clause has nothing left to do.

        Parameters
        ----------
        stack : tuple[_Frame, ...]
            The continuation of the resumption.

        Returns
        -------
        tuple[tuple[int, ...], tuple[_Frame, ...]]
            For a resumption in tail position, at the end of its clause or of
            conditionals that end it, the joins of those conditionals still
            awaited, innermost first, and the continuation beyond the clause.
            For any other resumption, no join and its own continuation.
        """
        joins: list[int] = []
        for position, frame in enumerate(stack):
            if isinstance(frame, _ClauseFrame):
                return tuple(joins), stack[position + 1 :]
            if not isinstance(frame, _JoinFrame):
                break
            if frame.serial in self.awaited:
                joins.append(frame.serial)
        return (), stack

    def enter(
        self, call: Call, stack: tuple[_Frame, ...]
    ) -> tuple[tuple[Local, ...], Computation] | None:
        """The body of a callee that requests from a handler around the call.

        Parameters
        ----------
        call : Call
            The call.
        stack : tuple[_Frame, ...]
            The continuation of the call.

        Returns
        -------
        tuple[tuple[Local, ...], Computation] or None
            The callee's parameters and body at the call's static arguments,
            or ``None`` for a callee whose row names no handled instance,
            which stays a call.

        Raises
        ------
        _Undischarged
            If the callee is being entered already, since the requests it
            makes then depend on the values it is given.
        """
        handled = {
            frame.instance: frame.handler
            for frame in reversed(stack)
            if isinstance(frame, _HandlerFrame)
        }
        requested = [
            handled[entry.instance]
            for entry in call.effects.entries
            if entry.instance in handled
        ]
        if not requested and (call.effects.tail is None or not handled):
            return None
        callee = self.tables.computations[call.callee]
        if callee.id == self.owner.id or call.callee in _entered(stack):
            handler = requested[0] if requested else next(iter(handled.values()))
            raise _Undischarged(
                "recursion",
                f"reaches a recursive call of `{call.name}` that requests from the "
                f"handler `{handler.name}`, so how often its clauses resume depends "
                f"on the values the call is given",
                call.origin,
            )
        statics = instantiate_telescope(callee.telescope, call.static_arguments)
        return (
            tuple(
                Local(name=local.name, type=substitute_type(local.type, statics))
                for local in callee.parameters
            ),
            substitute_computation(callee.body, statics),
        )

    # ------------------------------------------------------------------
    # conditionals

    def branch(
        self,
        made: _Statements,
        rebuild: Callable[[tuple[Computation, ...], TypeExpr], Computation],
        branches: tuple[tuple[Computation, _Environment], ...],
        stack: tuple[_Frame, ...],
        resumptions: tuple[int, ...],
        *,
        duplicable: bool,
        test_may_fail: bool = False,
        pattern_locals: frozenset[str] = frozenset(),
    ) -> _Path | _Meeting:
        """Reduce the branches of a conditional, and bring them together.

        Branches that arrive at one join with one continuation, up to the
        values of handler parameters, meet: the conditional is bound to what
        the branches' values and parameters differ in, and the continuation
        is reduced once. A branch that a clause ends early arrives at the
        join around the clause's handler, so the other branches are followed
        there. Branches that meet at no join are followed to the end.

        Parameters
        ----------
        made : tuple[tuple[Local, Computation], ...]
            The statements before the conditional.
        rebuild : Callable[[tuple[Computation, ...], TypeExpr], Computation]
            The conditional over its rewritten branches and their type.
        branches : tuple[tuple[Computation, Mapping[str, Value]], ...]
            Each branch, and the environment it is read under.
        stack : tuple[_Frame, ...]
            The continuation of the conditional.
        resumptions : tuple[int, ...]
            The active shot path at the conditional.
        duplicable : bool
            Whether the conditional may be stated more than once.
        test_may_fail : bool
            Whether the scrutinee must keep its domain checks.
        pattern_locals : frozenset[str]
            The names in scope only within the conditional's case patterns.

        Returns
        -------
        _Path | _Meeting
            Where the branches meet, when the reduction continues there, or
            how the conditional ended.

        Raises
        ------
        _Undischarged
            If a handler cannot be discharged.
        """
        own = self.ordinal()
        joins = [own]
        for frame in stack:
            if isinstance(frame, _JoinFrame):
                if frame.serial in self.awaited:
                    break
                joins.append(frame.serial)
        self.awaited.update(joins)
        path: _Path = _Fork(
            statements=made,
            rebuild=rebuild,
            paths=tuple(
                self.reduce(
                    body, environment, (_JoinFrame(serial=own), *stack), resumptions
                )
                for body, environment in branches
            ),
            duplicable=duplicable,
            test_may_fail=test_may_fail,
            pattern_locals=pattern_locals,
        )
        for serial in joins:
            path = self.settled(path)
            self.awaited.discard(serial)
            if isinstance(path, _Arrival):
                if path.join != serial:
                    if path.join in joins:
                        continue
                    self.awaited.difference_update(joins)
                    return path
                self.awaited.difference_update(joins)
                outer = stack[0] if stack else None
                if (
                    path.resumed
                    and isinstance(outer, _JoinFrame)
                    and outer.serial in self.awaited
                ):
                    # The resumption that ends this conditional ends the one
                    # around it.
                    return path.with_(join=outer.serial)
                return _Meeting(
                    statements=path.statements,
                    value=path.value,
                    stack=path.stack,
                    resumptions=path.resumptions,
                )
            path = self.follow(path, serial)
        return self.settled(path)

    def settled(self, path: _Path) -> _Path:
        """A path with every conditional met whose branches have met.

        Parameters
        ----------
        path : _Path
            The path.

        Returns
        -------
        _Path
            The path, each conditional in it whose branches arrived at one
            join with one continuation an arrival there.
        """
        if isinstance(path, _Arrival):
            return path
        fork = path.with_(paths=tuple(self.settled(item) for item in path.paths))
        met = self.meet(fork)
        return fork if met is None else met

    def follow(self, path: _Path, serial: int) -> _Path:
        """Continue the paths that arrived at a join past it.

        Parameters
        ----------
        path : _Path
            How a branch ended.
        serial : int
            The join, which is no longer awaited.

        Returns
        -------
        _Path
            How the branch ends past the join.
        """
        if isinstance(path, _Fork):
            return path.with_(
                paths=tuple(self.follow(item, serial) for item in path.paths)
            )
        if path.join != serial:
            return path
        further = self.reduce(path.value, {}, path.stack, path.resumptions)
        return further.with_(statements=(*path.statements, *further.statements))

    def meet(self, fork: _Fork) -> _Arrival | None:
        """Bring the branches of a conditional together at one join.

        Parameters
        ----------
        fork : _Fork
            The conditional and how each branch ended.

        Returns
        -------
        _Arrival or None
            The arrival of the whole conditional, or ``None`` when its
            branches did not arrive at one join with one continuation.
        """
        arrivals = [path for path in fork.paths if isinstance(path, _Arrival)]
        first = arrivals[0] if arrivals else None
        if (
            first is None
            or len(arrivals) != len(fork.paths)
            or first.join is None
            or any(
                item.join != first.join
                or item.resumed != first.resumed
                or item.resumptions != first.resumptions
                or not _same(item.stack, first.stack)
                for item in arrivals
            )
        ):
            return None
        differing: list[_Difference] = []
        branch_locals = fork.pattern_locals.union(
            local.name for item in arrivals for local, _ in item.statements
        )
        value = self.reconciled(
            tuple(item.value for item in arrivals),
            self.accepts(first.stack),
            "chosen",
            differing,
            branch_locals,
        )
        frames: list[_Frame] = []
        for position, frame in enumerate(first.stack):
            if not isinstance(frame, _HandlerFrame):
                frames.append(frame)
                continue
            rows = [
                cast(_HandlerFrame, item.stack[position]).arguments for item in arrivals
            ]
            carried = tuple(
                self.reconciled(
                    tuple(row[slot] for row in rows),
                    substitute_type(parameter.type, frame.statics),
                    parameter.name,
                    differing,
                    branch_locals,
                )
                for slot, parameter in enumerate(frame.handler.parameters)
            )
            frames.append(
                frame if carried == frame.arguments else frame.carrying(carried)
            )
        stated = self.stated(
            fork.rebuild,
            arrivals,
            differing,
            duplicable=fork.duplicable,
            test_may_fail=fork.test_may_fail,
        )
        # The branches' own statements are charged already, so the
        # conditional is charged for itself and for the copies it makes.
        copied = sum(_size(first) for _, first in stated)
        charged = sum(_size(first) for item in arrivals for _, first in item.statements)
        self.count(max(copied - charged, 0))
        return _Arrival(
            join=first.join,
            resumed=first.resumed,
            resumptions=first.resumptions,
            statements=(*fork.statements, *stated),
            value=_read_chosen(value, differing, stated),
            stack=tuple(
                frame.carrying(
                    tuple(
                        _read_chosen(item, differing, stated)
                        for item in frame.arguments
                    )
                )
                if isinstance(frame, _HandlerFrame) and differing
                else frame
                for frame in frames
            ),
        )

    def reconciled(
        self,
        values: tuple[Value, ...],
        type_: TypeExpr,
        hint: str,
        differing: list[_Difference],
        branch_locals: frozenset[str],
    ) -> Value:
        """The value a conditional gives from the value of each branch.

        Parameters
        ----------
        values : tuple[Value, ...]
            The value of each branch.
        type_ : TypeExpr
            Their type.
        hint : str
            The preferred name of the conditional's result.
        differing : list[_Difference]
            What the branches differ in, extended with the parts of the
            values that do.
        branch_locals : frozenset[str]
            Names bound within a branch that are unavailable at the join.

        Returns
        -------
        Value
            The value the branches agree on when it is in scope at the
            join, or a local standing for the conditional. Tuples and
            applications of one constructor are reconciled field by field.
        """
        first = values[0]
        if all(item == first for item in values) and _read(first).isdisjoint(
            branch_locals
        ):
            return first
        if all(isinstance(item, TupleValue) for item in values):
            rows = [cast(TupleValue, item).items for item in values]
            return cast(TupleValue, first).with_(
                items=tuple(
                    self.reconciled(
                        tuple(row[slot] for row in rows),
                        cast(TypeExpr, component),
                        hint,
                        differing,
                        branch_locals,
                    )
                    for slot, component in enumerate(_arguments(type_))
                )
            )
        if all(
            isinstance(item, ConstructorValue)
            and item.constructor == cast(ConstructorValue, first).constructor
            and item.static_arguments == cast(ConstructorValue, first).static_arguments
            for item in values
        ):
            head = cast(ConstructorValue, first)
            rows = [cast(ConstructorValue, item).fields for item in values]
            return head.with_(
                fields=tuple(
                    self.reconciled(
                        tuple(row[slot] for row in rows),
                        component,
                        hint,
                        differing,
                        branch_locals,
                    )
                    for slot, component in enumerate(self.tables.field_types(head))
                )
            )
        local = Local(name=self.fresh(hint), type=type_)
        differing.append(_Difference(local=local, values=values))
        return Var(local=local)

    def stated(
        self,
        rebuild: Callable[[tuple[Computation, ...], TypeExpr], Computation],
        arrivals: list[_Arrival],
        differing: list[_Difference],
        *,
        duplicable: bool,
        test_may_fail: bool,
    ) -> _Statements:
        """The statements binding what a conditional's branches differ in.

        Branches that can be duplicated are stated once per part they differ
        in, each with the values the part reads. Other branches are stated
        once, their parts as one tuple.

        Parameters
        ----------
        rebuild : Callable[[tuple[Computation, ...], TypeExpr], Computation]
            The conditional over its rewritten branches and their type.
        arrivals : list[_Arrival]
            The branches.
        differing : list[_Difference]
            The parts.
        duplicable : bool
            Whether the conditional may be stated more than once.
        test_may_fail : bool
            Whether evaluating the scrutinee can fail.

        Returns
        -------
        tuple[tuple[Local, Computation], ...]
            The statements.
        """
        if not differing:
            if not test_may_fail and not any(
                _live(item.statements, frozenset()) for item in arrivals
            ):
                return ()
            unit = LiteralValue(value=None, type=UNIT)
            binder = Local(name=self.fresh("done"), type=UNIT)
            branches = tuple(
                _sequence(item.statements, Return(value=unit)) for item in arrivals
            )
            return ((binder, rebuild(branches, UNIT)),)
        if len(differing) == 1 or (
            duplicable
            and all(
                _can_duplicate(statement[1])
                for item in arrivals
                for statement in item.statements
            )
        ):
            return tuple(
                (
                    part.local,
                    rebuild(
                        tuple(
                            _sequence(item.statements, Return(value=value))
                            for item, value in zip(arrivals, part.values, strict=True)
                        ),
                        part.local.type,
                    ),
                )
                for part in differing
            )
        joint = product_type(*(part.local.type for part in differing))
        binder = Local(name=self.fresh("chosen"), type=joint)
        branches = tuple(
            _sequence(
                item.statements,
                Return(
                    value=TupleValue(
                        items=tuple(part.values[row] for part in differing),
                        result_type=joint,
                    )
                ),
            )
            for row, item in enumerate(arrivals)
        )
        return ((binder, rebuild(branches, joint)),)

    def accepts(self, stack: tuple[_Frame, ...]) -> TypeExpr:
        """The type of the value a continuation awaits.

        Parameters
        ----------
        stack : tuple[_Frame, ...]
            The continuation, innermost frame first.

        Returns
        -------
        TypeExpr
            The type.
        """
        for frame in stack:
            if isinstance(frame, _BindFrame):
                return frame.binder.type
            if isinstance(frame, _HandlerFrame):
                return substitute_type(frame.handler.input_type, frame.statics)
            if isinstance(frame, _ClauseFrame):
                return frame.answer
            if isinstance(frame, _CallFrame):
                return frame.result
        return self.owner.type.result

    def matched(
        self, term: Case, scrutinee: ConstructorValue, environment: _Environment
    ) -> tuple[_Environment, Computation]:
        """The branch of a case analysis a constructor application selects.

        Parameters
        ----------
        term : Case
            The case analysis.
        scrutinee : ConstructorValue
            The application.
        environment : Mapping[str, Value]
            The value each local stands for.

        Returns
        -------
        tuple[Mapping[str, Value], Computation]
            The environment extended by the branch's fields, and the
            branch's body at the application's static arguments.
        """
        branch = term.branch(scrutinee.constructor)
        if branch is None:
            assert term.otherwise is not None
            return environment, term.otherwise
        local = scrutinee.static_arguments[
            len(scrutinee.static_arguments) - len(branch.static_arguments) :
        ]
        rigid = {
            variable.identity: argument
            for variable, argument in zip(branch.static_arguments, local, strict=True)
            if isinstance(variable, TypeVariable | IndexVariable | EffectVariable)
            and variable.identity is not None
        }
        body = cast(Computation, _refined(branch.body, rigid)) if rigid else branch.body
        fields = {
            field.name: value
            for field, value in zip(branch.fields, scrutinee.fields, strict=True)
        }
        return {**environment, **fields}, body

    def case(
        self,
        made: _Statements,
        term: Case,
        scrutinee: Value,
        environment: _Environment,
        stack: tuple[_Frame, ...],
        resumptions: tuple[int, ...],
    ) -> _Path | _Meeting:
        """Reduce a case analysis on a value known only at run time.

        Parameters
        ----------
        made : tuple[tuple[Local, Computation], ...]
            The statements before it.
        term : Case
            The case analysis.
        scrutinee : Value
            The value analyzed, over the rewritten body's names.
        environment : Mapping[str, Value]
            The value each local stands for.
        stack : tuple[_Frame, ...]
            The continuation.
        resumptions : tuple[int, ...]
            The active shot path at the case analysis.

        Returns
        -------
        _Path | _Meeting
            Where the branches meet, or how the case analysis ended.

        Raises
        ------
        _Undischarged
        If the branches cannot meet, or a repeated case would have to
        copy branch-local static arguments or an indexed motive.
        """
        repeated = any(branch.scope in self.scopes for branch in term.branches)
        if repeated and (
            term.motive.indices
            or any(branch.static_arguments for branch in term.branches)
        ):
            raise _Undischarged(
                "case",
                "branches with `case` on a value known only at run time, and "
                "copying the case would require freshening static constructor "
                "arguments or an indexed motive",
                self.owner.origin,
            )
        branches: list[tuple[Computation, _Environment]] = []
        patterns: list[CaseBranch] = []
        for branch in term.branches:
            fields = tuple(
                Local(name=self.fresh(field.name), type=field.type)
                for field in branch.fields
            )
            branches.append(
                (
                    branch.body,
                    {
                        **environment,
                        **{
                            field.name: Var(local=local)
                            for field, local in zip(branch.fields, fields, strict=True)
                        },
                    },
                )
            )
            scope = branch.scope
            if repeated:
                # A non-indexed pattern without static arguments introduces
                # no skolems or refinement evidence under this identity.
                scope = StaticScopeId.derive(
                    "discharged-case", str(self.owner.id), str(scope), self.ordinal()
                )
            patterns.append(branch.with_(fields=fields, scope=scope))
        if term.otherwise is not None:
            branches.append((term.otherwise, environment))
        self.scopes.update(branch.scope for branch in patterns)

        def rebuild(bodies: tuple[Computation, ...], type_: TypeExpr) -> Computation:
            """The case analysis over its rewritten branches.

            Parameters
            ----------
            bodies : tuple[Computation, ...]
                The rewritten branches.
            type_ : TypeExpr
                The type they have.

            Returns
            -------
            Computation
                The case analysis.
            """
            named = bodies if term.otherwise is None else bodies[:-1]
            return Case(
                scrutinee=scrutinee,
                motive=CaseMotive(indices=term.motive.indices, result_type=type_),
                branches=tuple(
                    pattern.with_(body=body)
                    for pattern, body in zip(patterns, named, strict=True)
                ),
                otherwise=None if term.otherwise is None else bodies[-1],
            )

        path = self.branch(
            made,
            rebuild,
            tuple(branches),
            stack,
            resumptions,
            duplicable=False,
            test_may_fail=_value_may_fail(scrutinee),
            pattern_locals=frozenset(
                field.name for pattern in patterns for field in pattern.fields
            ),
        )
        if isinstance(path, _Fork) and stack:
            raise _Undischarged(
                "case",
                "branches with `case` on a value known only at run time, and the "
                "branches do not meet before an outer continuation",
                self.owner.origin,
            )
        return path

    # ------------------------------------------------------------------
    # assembly

    def close(self, path: _Path, result: TypeExpr) -> Computation:
        """A finished path as a computation.

        Parameters
        ----------
        path : _Path
            The path.
        result : TypeExpr
            The type of its value.

        Returns
        -------
        Computation
            The computation.
        """
        if isinstance(path, _Arrival):
            return _sequence(path.statements, Return(value=path.value))
        return _sequence(
            path.statements,
            path.rebuild(
                tuple(self.close(item, result) for item in path.paths), result
            ),
        )


class _Tables:
    """A module's declarations, by identity.

    Parameters
    ----------
    module : QiecModule
        The module.
    """

    def __init__(self, module: QiecModule) -> None:
        self._module = module
        self.handlers: dict[HandlerId, HandlerDef] = {
            item.id: item for item in module.handlers
        }
        self.multi_shot_operations = frozenset(
            clause.operation
            for handler in module.handlers
            for clause in handler.clauses
            if clause.grade is ResumptionGrade.UNRESTRICTED
        )
        self.computations: dict[ComputationId, NamedComputation] = {
            item.id: item for item in module.computations
        }
        self.operations = _operations(module)
        self.multi_shot_effects = frozenset(
            self.operations[operation][0].ref.id
            for operation in self.multi_shot_operations
        )
        self.constructors: dict[ConstructorId, ConstructorDecl] = {
            item.id: item for item in module.constructors
        }
        self.families = {item.id: item for item in module.families}
        self.families_by_type = {
            item.type_constructor.id: item for item in module.families
        }

    @cached_property
    def registry(self) -> KernelRegistry:
        """Resolve the checked signatures used to re-infer a discharged body.

        Returns
        -------
        KernelRegistry
            The module registry with the original nominal calling types.
        """
        return validate_module(self._module)

    def opaque_capture(self, value: Value) -> bool:
        """Check whether a captured symbolic value may be nonduplicable.

        Parameters
        ----------
        value : Value
            A value from the symbolic environment or handler parameters.

        Returns
        -------
        bool
            Whether its runtime copy permission may depend on an opaque
            value. A known constructor contributes its own fields.
        """
        if isinstance(value, Var):
            fields = (value.local.type,)
        elif isinstance(value, AttachmentRef):
            fields = (value.type,)
        elif isinstance(value, TupleValue):
            fields = (value.result_type,)
        elif isinstance(value, ConstructorValue):
            fields = self.field_types(value)
        else:
            return False
        return self._opaque_fields(fields)

    def _opaque_fields(self, fields: tuple[TypeExpr, ...]) -> bool:
        """Follow actual fields of products and declared data constructors.

        Parameters
        ----------
        fields : tuple of TypeExpr
            Types for the possible runtime fields of a captured value.

        Returns
        -------
        bool
            Whether a field is opaque or its type cannot be established
            by this finite inspection.
        """
        pending: list[tuple[TypeExpr, dict[TypeId, tuple[StaticArgument, ...]]]] = [
            (field, {}) for field in fields
        ]
        while pending:
            type_, active = pending.pop()
            if isinstance(type_, TypeVariable) or sampled_element(type_) is not None:
                return True
            if not isinstance(type_, TypeApplication):
                continue
            if type_.constructor.name.startswith("Product"):
                items = cast(tuple[TypeExpr, ...], type_.arguments)
                if type_.constructor.id == product_type(*items).constructor.id:
                    pending.extend((item, active) for item in items)
                    continue
            family = self.families_by_type.get(type_.constructor.id)
            if family is None:
                continue
            arguments = type_.arguments[: len(family.parameters)]
            previous = active.get(type_.constructor.id)
            if previous is not None:
                # Ignoring result indices checks every constructor at these
                # parameters. A change of parameters can grow without bound.
                if arguments != previous:
                    return True
                continue
            nested = {**active, type_.constructor.id: arguments}
            substitution = instantiate_telescope(family.parameters, arguments)
            for identity in family.constructors:
                pending.extend(
                    (substitute_type(field.type, substitution), nested)
                    for field in self.constructors[identity].fields
                )
        return False

    def field_types(self, value: ConstructorValue) -> tuple[TypeExpr, ...]:
        """The types of a constructor application's fields.

        Parameters
        ----------
        value : ConstructorValue
            The application.

        Returns
        -------
        tuple[TypeExpr, ...]
            One type per field, at the application's static arguments.
        """
        constructor = self.constructors[value.constructor]
        family = self.families[constructor.family]
        count = len(family.parameters)
        substitution = _combined(
            instantiate_telescope(family.parameters, value.static_arguments[:count]),
            instantiate_telescope(
                constructor.telescope, value.static_arguments[count:]
            ),
        )
        return tuple(
            substitute_type(field.type, substitution) for field in constructor.fields
        )


def _entry_type(type_: TypeExpr) -> TypeExpr:
    """The type of a tensor's entries along its outermost axis.

    Parameters
    ----------
    type_ : TypeExpr
        The tensor type.

    Returns
    -------
    TypeExpr
        The element type, or the tensor type one rank lower.
    """
    split = tensor_shape(type_)
    assert split is not None
    element, dimensions = split
    return tensor_type(element, dimensions[1:]) if dimensions[1:] else element


def _arguments(type_: TypeExpr) -> tuple[StaticArgument, ...]:
    """The components of a product type.

    Parameters
    ----------
    type_ : TypeExpr
        The product type.

    Returns
    -------
    tuple[StaticArgument, ...]
        Its components.
    """
    return cast(tuple[StaticArgument, ...], getattr(type_, "arguments"))


def _if(
    condition: Value,
) -> Callable[[tuple[Computation, ...], TypeExpr], Computation]:
    """The conditional on a condition, over its rewritten branches.

    Parameters
    ----------
    condition : Value
        The condition.

    Returns
    -------
    Callable[[tuple[Computation, ...], TypeExpr], Computation]
        The conditional.
    """

    def rebuild(branches: tuple[Computation, ...], _type: TypeExpr) -> Computation:
        """The conditional over its rewritten branches.

        Parameters
        ----------
        branches : tuple[Computation, ...]
            The branch where the condition holds, and the other.
        _type : TypeExpr
            The type they have, which a conditional does not record.

        Returns
        -------
        Computation
            The conditional.
        """
        then, otherwise = branches
        return If(condition=condition, then=then, otherwise=otherwise)

    return rebuild


def _awaiting(stack: tuple[_Frame, ...], default: str) -> str:
    """The name a continuation binds its value to.

    Parameters
    ----------
    stack : tuple[_Frame, ...]
        The continuation, innermost frame first.
    default : str
        The name when the continuation binds nothing.

    Returns
    -------
    str
        The binder's name, which a call's sites are named under.
    """
    frame = stack[0] if stack else None
    return frame.binder.name if isinstance(frame, _BindFrame) else default


def _active_addresses(stack: tuple[_Frame, ...]) -> tuple[Var, ...]:
    """Read the inlined calls and instances contributing to the address.

    Parameters
    ----------
    stack : tuple[_Frame, ...]
        The symbolic continuation, innermost first.

    Returns
    -------
    tuple[Var, ...]
        The surviving allocations, outermost first.
    """
    retired = {
        frame.previous_address
        for frame in stack
        if isinstance(frame, _CallFrame) and frame.previous_address is not None
    }
    return tuple(
        frame.address
        for frame in reversed(stack)
        if isinstance(frame, _CallFrame | _InstanceAddressFrame | _HandlerReturnFrame)
        and frame.address not in retired
    )


def _entered(stack: tuple[_Frame, ...]) -> frozenset[ComputationId]:
    """The computations a continuation is inside of.

    Parameters
    ----------
    stack : tuple[_Frame, ...]
        The continuation.

    Returns
    -------
    frozenset[ComputationId]
        Every computation entered and not returned from. A computation a
        running clause captured is left out, since the clause runs outside
        the handler that captured it.
    """
    return frozenset(frame.callee for frame in stack if isinstance(frame, _CallFrame))


def _captured_clause_address(
    site: SiteId, captured: tuple[_Frame, ...]
) -> DynamicAddressFrame | HandlerClauseAddress:
    """Derive the clause address from the continuation that entered it.

    Parameters
    ----------
    site : SiteId
        The handled operation's static site.
    captured : tuple[_Frame, ...]
        The continuation inside the handler, innermost first.

    Returns
    -------
    DynamicAddressFrame or HandlerClauseAddress
        A fixed or deferred relative address.
    """
    components = tuple(
        frame.origin.site_id() if isinstance(frame, _CallFrame) else frame.address
        for frame in reversed(captured)
        if isinstance(frame, _CallFrame | _InstanceAddressFrame | _HandlerReturnFrame)
    )
    if any(isinstance(component, Var) for component in components):
        return HandlerClauseAddress(site=site, captured=components)
    return _clause_address(
        site,
        tuple(component for component in components if isinstance(component, SiteId)),
    )


def _clause_path(stack: tuple[_Frame, ...]) -> _ClausePath:
    """Find the active clause ancestry of a symbolic continuation.

    Parameters
    ----------
    stack : tuple[_Frame, ...]
        The continuation, innermost frame first.

    Returns
    -------
    _ClausePath
        The ancestry set by the nearest clause or shot boundary.
    """
    return next(
        (
            frame.clause_path
            for frame in stack
            if isinstance(frame, _ClauseFrame | _ShotFrame)
        ),
        (),
    )


def _same(left: tuple[_Frame, ...], right: tuple[_Frame, ...]) -> bool:
    """Whether two continuations carry the same control and shot information.

    Parameters
    ----------
    left : tuple[_Frame, ...]
        One continuation.
    right : tuple[_Frame, ...]
        The other.

    Returns
    -------
    bool
        True when they hold the same frames in order. Handler parameters may
        differ because the join reconciles them.
    """
    return len(left) == len(right) and all(
        a is b
        or (
            isinstance(a, _HandlerFrame)
            and isinstance(b, _HandlerFrame)
            and a.serial == b.serial
        )
        or (
            isinstance(a, _ClauseFrame)
            and isinstance(b, _ClauseFrame)
            and a.serial == b.serial
            and a.next_shot == b.next_shot
            and a.shared_by_shots == b.shared_by_shots
        )
        or (
            isinstance(a, _ShotFrame)
            and isinstance(b, _ShotFrame)
            and a.resumptions == b.resumptions
            and a.clause_path == b.clause_path
        )
        for a, b in zip(left, right, strict=True)
    )


def _read_chosen(
    value: Value,
    differing: list[_Difference],
    stated: _Statements,
) -> Value:
    """A reconciled value reading the statements that bind its parts.

    Parameters
    ----------
    value : Value
        The value, whose differing parts are locals.
    differing : list[_Difference]
        The parts.
    stated : tuple[tuple[Local, Computation], ...]
        The statements made for them: one per part, or one tuple of them.

    Returns
    -------
    Value
        The value, its parts read by name or as components of the tuple.
    """
    if len(stated) == len(differing):
        return value
    joint = Var(local=stated[0][0])
    reads = {
        part.local.name: Projection(
            value=joint, position=position, result_type=part.local.type
        )
        for position, part in enumerate(differing)
    }

    def rewrite(term: Value) -> Value:
        """Read each part as a component of the tuple.

        Parameters
        ----------
        term : Value
            A part of the reconciled value.

        Returns
        -------
        Value
            The rewritten part.
        """
        if isinstance(term, Var):
            return reads.get(term.local.name, term)
        if isinstance(term, TupleValue):
            return term.with_(items=tuple(rewrite(item) for item in term.items))
        if isinstance(term, ConstructorValue):
            return term.with_(fields=tuple(rewrite(item) for item in term.fields))
        return term

    return rewrite(value)


def installs_handler(computation: NamedComputation) -> bool:
    """Whether a computation's body installs a handler or makes an instance.

    Parameters
    ----------
    computation : NamedComputation
        The computation.

    Returns
    -------
    bool
        True when a ``handle`` or a local instance occurs in the body.
    """
    return any(
        isinstance(term, Handle | NewInstance) for term in _subterms(computation.body)
    )


def discharge_computation(
    computation: NamedComputation, module: QiecModule
) -> NamedComputation | DischargeObstacle:
    """Discharge one computation's handlers.

    Parameters
    ----------
    computation : NamedComputation
        A checked computation of the module.
    module : QiecModule
        The module, whose handlers and callees are read.

    Returns
    -------
    NamedComputation | DischargeObstacle
        The computation with a body that installs no handler, or why its
        handlers remain.
    """
    return _discharged(computation, _Tables(module))


def _discharged(
    computation: NamedComputation, tables: _Tables
) -> NamedComputation | DischargeObstacle:
    """Discharge one computation's handlers, over a module's tables.

    Parameters
    ----------
    computation : NamedComputation
        A checked computation of the module.
    tables : _Tables
        The module's declarations.

    Returns
    -------
    NamedComputation | DischargeObstacle
        The computation with a body that installs no handler, or why its
        handlers remain.
    """
    discharger = _Discharger(computation, tables)
    try:
        body = discharger.body()
    except _Undischarged as error:
        return DischargeObstacle(
            computation=computation.name,
            kind=error.kind,
            reason=error.reason,
            origin=error.origin,
        )
    reduced = computation.with_(body=body)
    declared = computation.type
    if declared.effects.tail is None and declared.effects.entries:
        actual = _infer_named_body(reduced, tables.registry)
        if actual.result == declared.result and _strict_closed_subrow(
            actual.effects, declared.effects
        ):
            return _WeakenedComputation(
                id=computation.id,
                name=computation.name,
                telescope=computation.telescope,
                parameters=computation.parameters,
                body=body,
                type=declared,
                origin=computation.origin,
                body_effects=actual.effects,
            )
    return reduced


def _shared_transition_operations(
    computation: NamedComputation, tables: _Tables
) -> frozenset[OperationId]:
    """Find repeated direct requests whose state or abort clauses have a prefix.

    Parameters
    ----------
    computation : NamedComputation
        The source definition that installs the handler.
    tables : _Tables
        The resolved source declarations.

    Returns
    -------
    frozenset of OperationId
        The candidate clauses. State specialization checks the actual
        address-inert transition body before it emits an application.
    """
    installation = computation.body
    if (
        not isinstance(installation, Handle)
        or computation.telescope
        or computation.type.effects != EMPTY_ROW
        or installation.static_arguments
    ):
        return frozenset()
    handler = tables.handlers[installation.handler]
    if (
        not handler.parameters
        or _handler_obstacle(handler) is not None
        or any(
            clause.grade not in (ResumptionGrade.LINEAR, ResumptionGrade.ZERO)
            for clause in handler.clauses
        )
    ):
        return frozenset()
    has_abort = any(clause.grade is ResumptionGrade.ZERO for clause in handler.clauses)
    requests: Counter[OperationId] = Counter()
    for term in _subterms(installation.computation):
        if isinstance(term, Perform):
            if (
                term.request.instance != installation.instance
                or term.request.static_arguments
            ):
                return frozenset()
            requests[term.request.operation] += 1
        elif not isinstance(term, Bind | Return) and (
            not has_abort or not isinstance(term, If)
        ):
            return frozenset()
    return frozenset(
        clause.operation
        for clause in handler.clauses
        if requests[clause.operation] > 1 and isinstance(clause.body, Bind)
    )


def _has_shared_state_calls(computation: NamedComputation, tables: _Tables) -> bool:
    """Check whether ordinary discharge would duplicate a closed state callee.

    Each reachable body is inspected once. The recursive-state transform
    independently checks its full admission conditions before rewriting.

    Parameters
    ----------
    computation : NamedComputation
        The original definition.
    tables : _Tables
        The checked source definitions indexed by identity.

    Returns
    -------
    bool
        Whether the root installs a state handler and its acyclic handled call
        graph has more than one source occurrence of a call to one callee.
    """
    installation = computation.body
    if (
        not isinstance(installation, Handle)
        or computation.telescope
        or computation.type.effects != EMPTY_ROW
        or installation.static_arguments
    ):
        return False
    handler = tables.handlers[installation.handler]
    if (
        not handler.parameters
        or _handler_obstacle(handler) is not None
        or any(
            clause.grade not in (ResumptionGrade.LINEAR, ResumptionGrade.ZERO)
            for clause in handler.clauses
        )
    ):
        return False

    pending = [(computation.id, installation.computation)]
    seen = {computation.id}
    dependencies: dict[ComputationId, set[ComputationId]] = {}
    shared = False
    while pending:
        identity, body = pending.pop()
        callees: set[ComputationId] = set()
        dependencies[identity] = callees
        for term in _subterms(body):
            if isinstance(term, Handle | NewInstance | WithTraceAddresses):
                return False
            if not isinstance(term, Call) or term.effects == EMPTY_ROW:
                continue
            if (
                term.effects.tail is not None
                or len(term.effects.entries) != 1
                or term.effects.entries[0].instance != installation.instance
            ):
                return False
            callee = tables.computations[term.callee]
            if callee.telescope:
                return False
            callees.add(callee.id)
            if callee.id in seen:
                shared = True
            else:
                seen.add(callee.id)
                pending.append((callee.id, callee.body))
    if not shared:
        return False
    try:
        TopologicalSorter(dependencies).prepare()
    except CycleError:
        return False
    return True


def discharge_module(
    module: QiecModule, *, evidence_passing: bool = True, elements: bool = False
) -> DischargedModule:
    """Discharge the handlers of every computation of a module.

    Tail-resumptive handlers are compiled first, by evidence passing
    (`quivers.qiec.evidence_passing.pass_evidence`), which needs no
    continuation under any control. The handlers that remain are
    discharged as follows. A shared acyclic call graph or a repeated pure
    transition under an eligible state handler is specialized before
    ordinary reduction can copy the bodies. The same companion transform
    is available after a recursion obstacle.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    evidence_passing : bool
        Whether tail-resumptive handlers are compiled by evidence passing.
        Without it every handler goes through the steps that follow, which
        is how the two compilations are compared.
    elements : bool
        Whether an element of a finite family or sum becomes its position,
        as `quivers.qiec.erasure.erase_axes` states. By default it is held
        as itself, so an entry of the result takes the host values its
        source takes.

    Returns
    -------
    DischargedModule
        The module itself when no computation installs a handler, else the
        module with every dischargeable computation rewritten and one
        obstacle per computation left as it is.
    """
    return _discharge_module(
        module,
        share_pure_transitions=True,
        evidence_passing=evidence_passing,
        elements=elements,
    )


def _discharge_module(
    module: QiecModule,
    *,
    share_pure_transitions: bool,
    evidence_passing: bool = True,
    elements: bool = False,
) -> DischargedModule:
    """Select shared native transitions or the existing bounded target projection.

    Parameters
    ----------
    module : QiecModule
        The original checked source.
    share_pure_transitions : bool
        Whether the projection can retain address-inert pure applications.
    evidence_passing : bool
        Whether tail-resumptive handlers are compiled by evidence passing
        first.
    elements : bool
        Whether an element of a finite family or sum becomes its position,
        as `quivers.qiec.erasure.erase_axes` states.

    Returns
    -------
    DischargedModule
        The actual projection with its completed rewrites and refusals.
    """
    return discharge_first_order(
        first_order_module(module, elements=elements),
        share_pure_transitions=share_pure_transitions,
        evidence_passing=evidence_passing,
    )


def discharge_first_order(
    module: QiecModule,
    *,
    share_pure_transitions: bool = True,
    evidence_passing: bool = True,
) -> DischargedModule:
    """Discharge the handlers of a module already in its first-order form.

    Parameters
    ----------
    module : QiecModule
        The result of `quivers.qiec.elimination.first_order_module`, whose
        choice of how elements are held the discharge keeps.
    share_pure_transitions : bool
        Whether the projection can retain address-inert pure applications.
    evidence_passing : bool
        Whether tail-resumptive handlers are compiled by evidence passing
        first.

    Returns
    -------
    DischargedModule
        The projection with its completed rewrites and refusals, as
        `discharge_module` returns it.
    """
    evidence = (
        pass_evidence(module) if evidence_passing else EvidencePassing(module=module)
    )
    module = evidence.module
    computations: list[NamedComputation] = []
    companions: list[NamedComputation] = []
    obstacles: list[DischargeObstacle] = []
    rewrites: list[DischargeRewrite] = [
        DischargeRewrite(
            computation=rewrite.computation,
            method="evidence-passing",
            companions=rewrite.companions,
        )
        for rewrite in evidence.rewrites
    ]
    tables = _Tables(module)
    source = module
    for index, computation in enumerate(module.computations):
        if not installs_handler(computation):
            computations.append(computation)
            continue
        shared_operations = (
            _shared_transition_operations(computation, tables)
            if share_pure_transitions
            else frozenset()
        )
        result = (
            None
            if shared_operations or _has_shared_state_calls(computation, tables)
            else _discharged(computation, tables)
        )
        if result is None or (
            isinstance(result, DischargeObstacle) and result.kind == "recursion"
        ):
            try:
                specialized = _specialize_state(
                    source, computation.id, DISCHARGE_STATEMENTS, shared_operations
                )
            except StateSpecializationUnsupported:
                if result is None:
                    result = _discharged(computation, tables)
            else:
                generated = specialized.computations[len(source.computations) :]
                companions.extend(generated)
                rewrites.append(
                    DischargeRewrite(
                        computation=computation.id,
                        method="recursive-state",
                        companions=tuple(item.id for item in generated),
                    )
                )
                computations.append(specialized.computations[index])
                # Later installations reserve names against these companions,
                # while checking their reachability against the source.
                source = module.with_(
                    computations=(*module.computations, *companions),
                    families=specialized.families,
                    constructors=specialized.constructors,
                )
                continue
        if isinstance(result, DischargeObstacle):
            obstacles.append(result)
            computations.append(computation)
        else:
            computations.append(result)
            rewrites.append(
                DischargeRewrite(computation=computation.id, method="handler-discharge")
            )
    if any(
        new is not old
        for new, old in zip(computations, module.computations, strict=True)
    ):
        module = module.with_(
            computations=(*computations, *companions),
            families=source.families,
            constructors=source.constructors,
        )
    return DischargedModule(
        module=module,
        obstacles=tuple(obstacles),
        rewrites=tuple(rewrites),
    )


__all__ = [
    "DISCHARGE_STATEMENTS",
    "DISCHARGE_STEPS",
    "DischargeObstacle",
    "DischargeRewrite",
    "DischargedModule",
    "discharge_computation",
    "discharge_module",
]
