"""Evidence-passing compilation of tail-resumptive handlers.

A handler clause is *tail-resumptive* when every path through it computes a
reply without performing an effect and then resumes once, in tail position,
with the handler's parameters unchanged. Such a clause never needs its
continuation as a value: answering the request and resuming is the same as
running the clause's code where the request was made and returning the
reply [@xie2020evidently; @xie2021generalized]. A handler whose clauses are
all tail-resumptive, and whose return clause makes no request, is compiled
by *evidence passing*: the installation binds the handler's parameters once,
each request it would answer becomes the clause's code inlined at the
request site, and each named computation the request is reached through is
specialized to that evidence, receiving the handler's parameters as extra
arguments. The compiled computation installs no handler and captures no
continuation, whatever its control: recursion, a ``case`` on a value known
only at run time, and loops are compiled alike.

Evidence passing is the first carrier class of the representing-monad
classification: the carrier is the identity, read at the handler's
parameters. It keeps the reference machine's outward requests and their
addresses. An inlined clause allocates no call address, as a clause
activation allocates none, and its calls advance the call counter exactly
as the clause's own calls do. A specialized computation is entered at the
call it replaces. Its call frame carries a new name, so evidence passing
specializes only computations that make no outward request, where no
address can observe the frame.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.effects import (
    EMPTY_ROW,
    ComputationType,
    EffectRequest,
    EffectRow,
    HandlerDef,
    ResumptionGrade,
)
from quivers.qiec.identifiers import (
    ComputationId,
    EffectInstanceId,
    HandlerId,
    OperationId,
    SourceOrigin,
    StaticScopeId,
)
from quivers.qiec.module import (
    NamedComputation,
    QiecModule,
    _children,
    _UNSEARCHED,
    _return_observes_address,
)
from quivers.qiec.names import local_segment, member_name
from quivers.qiec.state_specialization import _LocalNames, _relocate
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_computation,
    substitute_type,
)
from quivers.qiec.terms import (
    Apply,
    ApplyPure,
    Bind,
    Call,
    CallAddress,
    Case,
    Computation,
    Handle,
    HandlerReturnAddress,
    If,
    InstanceAddress,
    Lambda,
    LetRec,
    Traverse,
    Loop,
    LiteralValue,
    Local,
    Mask,
    NewInstance,
    Perform,
    Resume,
    Return,
    Value,
    SumCase,
    VariantCase,
    VariantSplit,
    Var,
    WithTraceAddresses,
)
from quivers.qiec.types import (
    EffectVariable,
    FunctionType,
    IndexVariable,
    StaticArgument,
    TypeExpr,
    TypeVariable,
)


class EvidenceObstacle(QiecModel):
    """Why a computation's handlers are not compiled by evidence passing.

    Parameters
    ----------
    computation
        The computation's name.
    reason
        The obstacle, as a clause to follow "the computation".
    origin
        Where the obstacle is written, when the term records it.
    """

    computation: str
    reason: str
    origin: SourceOrigin | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )


class EvidenceRewrite(QiecModel):
    """One computation compiled by evidence passing.

    Parameters
    ----------
    computation
        The computation whose body was rewritten.
    handlers
        The handlers it installed whose requests became inlined clause code.
    companions
        The computations specialized to that evidence, which the rewritten
        body and the companions themselves call.
    """

    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handlers: tuple[HandlerId, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    companions: tuple[ComputationId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class EvidencePassing(QiecModel):
    """A module whose tail-resumptive handlers are compiled to direct code.

    Parameters
    ----------
    module
        The module with every rewritten computation replaced and every
        specialized companion appended.
    rewrites
        One record per rewritten computation, in source order.
    obstacles
        One record per computation that installs a tail-resumptive handler
        and was left as it is.
    """

    module: QiecModule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    rewrites: tuple[EvidenceRewrite, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    obstacles: tuple[EvidenceObstacle, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class ContinuationCapture(QiecModel):
    """One term of a module that can capture a continuation when it runs.

    Parameters
    ----------
    computation
        The name of the computation the term is written in.
    kind
        ``"handle"`` for an installed authored handler, whose requests
        capture the continuation up to it, and ``"resume"`` for a
        resumption, which reinstates one.
    handler
        The installed handler's name, for a ``"handle"`` capture.
    """

    computation: str
    kind: str
    handler: str = ""


class _NotPassable(Exception):
    """A computation leaves evidence passing, with the reason why.

    Parameters
    ----------
    reason : str
        The obstacle, to follow "the computation".
    origin : SourceOrigin | None
        Where it is written.
    """

    def __init__(self, reason: str, origin: SourceOrigin | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.origin = origin


def _descendants(root: QiecModel | tuple[QiecModel, ...]) -> Iterator[QiecModel]:
    """Every kernel node reachable from a node through its fields.

    Parameters
    ----------
    root : QiecModel | tuple[QiecModel, ...]
        The node, or a tuple of nodes, to start from.

    Yields
    ------
    QiecModel
        Each node, the root first, parents before their children.
    """
    pending = [root] if isinstance(root, QiecModel) else list(root)
    while pending:
        node = pending.pop()
        yield node
        queue = list(_children(node))
        while queue:
            item = queue.pop()
            if isinstance(item, QiecModel):
                pending.append(item)
            elif isinstance(item, tuple):
                queue.extend(item)


def _resumes(term: Computation) -> bool:
    """Whether a resumption occurs anywhere in a computation.

    Parameters
    ----------
    term : Computation
        The computation.

    Returns
    -------
    bool
        True when some subterm is a ``resume``.
    """
    return any(isinstance(node, Resume) for node in _descendants(term))


def _tail_reply(
    body: Computation, parameters: tuple[Local, ...] | None
) -> Computation | None:
    """A clause body with its tail resumptions replaced by returns.

    Parameters
    ----------
    body : Computation
        The authored clause body.
    parameters : tuple[Local, ...] | None
        The handler's parameters. A resumption must give them their own
        values, so the evidence the clause reads never changes. ``None``
        admits a resumption that gives them new values.

    Returns
    -------
    Computation or None
        The reply computation, or ``None`` when some path does not end in
        exactly one tail resumption that keeps the parameters, or a
        resumption occurs before the tail.
    """
    if isinstance(body, Resume):
        if parameters is not None:
            kept = tuple(Var(local=parameter) for parameter in parameters)
            if body.arguments and body.arguments != kept:
                return None
        return Return(value=body.value)
    if isinstance(body, Bind):
        if _resumes(body.first):
            return None
        then = _tail_reply(body.then, parameters)
        return None if then is None else body.with_(then=then)
    if isinstance(body, If):
        then = _tail_reply(body.then, parameters)
        otherwise = _tail_reply(body.otherwise, parameters)
        if then is None or otherwise is None:
            return None
        return body.with_(then=then, otherwise=otherwise)
    if isinstance(body, Case):
        branches = []
        for branch in body.branches:
            reply = _tail_reply(branch.body, parameters)
            if reply is None:
                return None
            branches.append(branch.with_(body=reply))
        return body.with_(branches=tuple(branches))
    return None


type _Field = QiecModel | tuple["_Field", ...] | str | int | float | bool | None


def _replaced_field(field: _Field, local: Local, value: Var | LiteralValue) -> _Field:
    """Replace reads of a local in one field, through nested tuples.

    Parameters
    ----------
    field : _Field
        A field of a term.
    local : Local
        The local whose reads are replaced.
    value : Var | LiteralValue
        The value read instead.

    Returns
    -------
    _Field
        The field, rebuilt only where it changed.
    """
    if isinstance(field, QiecModel):
        return _replaced(field, local, value)
    if isinstance(field, tuple):
        items = tuple(_replaced_field(item, local, value) for item in field)
        if all(a is b for a, b in zip(items, field, strict=True)):
            return field
        return items
    return field


def _replaced[N: QiecModel](node: N, local: Local, value: Var | LiteralValue) -> N:
    """Replace every read of a local by an immediate value.

    The kernel forbids rebinding a name within one body, so every read of
    ``local`` below its binder is a read of that binding.

    Parameters
    ----------
    node : QiecModel
        The term.
    local : Local
        The local whose reads are replaced.
    value : Var | LiteralValue
        The value read instead.

    Returns
    -------
    QiecModel
        The term with the reads replaced, rebuilt only where it changed.
    """
    if isinstance(node, Var) and node.local == local:
        return cast(N, value)
    changes: dict[str, _Field] = {}
    for name in type(node).__field_specs__:
        current = getattr(node, name)
        moved = _replaced_field(current, local, value)
        if moved is not current:
            changes[name] = moved
    return node.with_(**changes) if changes else node


def _reply_typed(term: Computation, reply: TypeExpr) -> Computation:
    """Retype the case analyses on the tail paths of a reply computation.

    A clause's case analysis produced the handler's answer; once its tail
    resumptions are returns, it produces the reply, so its motive's result
    type is the operation's.

    Parameters
    ----------
    term : Computation
        A reply computation built by `_tail_reply`.
    reply : TypeExpr
        The request's result type.

    Returns
    -------
    Computation
        The computation with each tail case analysis returning ``reply``.
    """
    if isinstance(term, Case):
        return term.with_(
            motive=term.motive.with_(result_type=reply),
            branches=tuple(
                branch.with_(body=_reply_typed(branch.body, reply))
                for branch in term.branches
            ),
        )
    if isinstance(term, Bind):
        return term.with_(then=_reply_typed(term.then, reply))
    if isinstance(term, If):
        return term.with_(
            then=_reply_typed(term.then, reply),
            otherwise=_reply_typed(term.otherwise, reply),
        )
    return term


def evidence_obstacle(handler: HandlerDef) -> str | None:
    """Why a handler is not compiled by evidence passing.

    Parameters
    ----------
    handler : HandlerDef
        A checked handler declaration.

    Returns
    -------
    str or None
        ``None`` when the handler is authored, introduces no effect, every
        clause is a one-shot tail resumption that keeps the parameters, and
        its return clause makes no request; otherwise the first property
        that fails, as a clause naming the handler.
    """
    if handler.implementation != "authored":
        return f"handler `{handler.name}` is foreign"
    if handler.introduced != EMPTY_ROW:
        return f"handler `{handler.name}` performs effects in its clauses"
    if _return_observes_address(handler):
        return f"the return clause of handler `{handler.name}` makes a request"
    for clause in handler.clauses:
        if clause.grade is not ResumptionGrade.LINEAR:
            return (
                f"a clause of handler `{handler.name}` has grade "
                f"{clause.grade.value}, not 1"
            )
        if clause.body is None or _tail_reply(clause.body, handler.parameters) is None:
            return (
                f"a clause of handler `{handler.name}` does not end every path "
                f"in one tail resumption that keeps its parameters"
            )
    return None


def resumes_in_tail(handler: HandlerDef) -> bool:
    """Whether every clause resumes once, in tail position, without effects.

    Unlike `is_tail_resumptive`, a resumption may give the handler's
    parameters new values, as a state handler's does.

    Parameters
    ----------
    handler : HandlerDef
        A checked handler declaration.

    Returns
    -------
    bool
        True when the handler is authored, introduces no effect, and every
        clause has grade 1 and ends every path in one tail resumption.
    """
    return (
        handler.implementation == "authored"
        and handler.introduced == EMPTY_ROW
        and all(
            clause.grade is ResumptionGrade.LINEAR
            and clause.body is not None
            and _tail_reply(clause.body, None) is not None
            for clause in handler.clauses
        )
    )


def is_tail_resumptive(handler: HandlerDef) -> bool:
    """Whether a handler is compiled by evidence passing.

    Parameters
    ----------
    handler : HandlerDef
        A checked handler declaration.

    Returns
    -------
    bool
        True when `evidence_obstacle` finds nothing.
    """
    return evidence_obstacle(handler) is None


def _closed(arguments: tuple[StaticArgument, ...]) -> bool:
    """Whether static arguments mention no static variable.

    Parameters
    ----------
    arguments : tuple[StaticArgument, ...]
        The arguments.

    Returns
    -------
    bool
        True when no type, index, or effect variable occurs in them.
    """
    return not any(
        isinstance(node, TypeVariable | IndexVariable | EffectVariable)
        for argument in arguments
        for node in _descendants(argument)
    )


class _Evidence(QiecModel):
    """A handler installed for one instance, compiled to evidence.

    Parameters
    ----------
    instance
        The instance the handler handles.
    handler
        The checked declaration, at its declared telescope.
    static_arguments
        The installation's static arguments.
    parameters
        The locals holding the handler's parameter values in the scope
        being compiled, one per handler parameter.
    """

    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    static_arguments: tuple[StaticArgument, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    parameters: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def key(self) -> tuple[str, ...]:
        """What a specialization to this evidence depends on.

        Returns
        -------
        tuple[str, ...]
            The instance, the handler, and the static arguments, which
            fix the inlined code; the parameter values are arguments.
        """
        return (
            str(self.instance),
            str(self.handler.id),
            repr(self.static_arguments),
        )


class _Kept(QiecModel):
    """A handler that stays installed, so it answers its own requests.

    Parameters
    ----------
    instance
        The instance the handler handles.
    handler
        The checked declaration.
    """

    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _Masked(QiecModel):
    """A mask in scope: the next handler of its instance is skipped.

    Parameters
    ----------
    instance
        The masked instance.
    """

    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type _Scope = _Evidence | _Kept | _Masked
type _Environment = tuple[_Scope, ...]
type _Key = tuple[ComputationId, tuple[tuple[str, ...], ...]]


def _innermost(
    environment: _Environment, instance: EffectInstanceId
) -> tuple[int, _Evidence | _Kept | None]:
    """The innermost handler a request to an instance reaches first.

    Parameters
    ----------
    environment : _Environment
        The scopes in force, outermost first.
    instance : EffectInstanceId
        The requested instance.

    Returns
    -------
    tuple[int, _Evidence | _Kept | None]
        The position of the handler in the environment and the handler,
        after skipping one handler per mask of the instance; ``(-1, None)``
        when the request leaves the compiled region.
    """
    skipped = 0
    for position in range(len(environment) - 1, -1, -1):
        scope = environment[position]
        if scope.instance != instance:
            continue
        if isinstance(scope, _Masked):
            skipped += 1
            continue
        if skipped:
            skipped -= 1
            continue
        return position, scope
    return -1, None


def _evidence_instances(environment: _Environment) -> frozenset[EffectInstanceId]:
    """The instances whose next handler, past every mask, is evidence.

    Parameters
    ----------
    environment : _Environment
        The scopes in force, outermost first.

    Returns
    -------
    frozenset[EffectInstanceId]
        Each instance a request would find evidence for.
    """
    return frozenset(
        scope.instance
        for scope in environment
        if isinstance(_innermost(environment, scope.instance)[1], _Evidence)
    )


def _answering(
    environment: _Environment, instance: EffectInstanceId, operation: OperationId
) -> _Evidence | None:
    """The evidence that answers a request, if the request reaches one.

    A request passes a partial handler without a clause for it, as the
    reference machine's dispatch does.

    Parameters
    ----------
    environment : _Environment
        The scopes in force, outermost first.
    instance : EffectInstanceId
        The requested instance.
    operation : OperationId
        The requested operation.

    Returns
    -------
    _Evidence or None
        The evidence whose clause answers the request, or ``None`` when an
        installed handler or a handler outside the compiled region does.

    Raises
    ------
    _NotPassable
        If the request reaches a kept partial handler that has no clause
        for it and would pass it on to evidence, which no longer exists
        as a handler at run time.
    """
    scopes = environment
    while True:
        position, scope = _innermost(scopes, instance)
        if scope is None:
            return None
        if scope.handler.clause(operation) is not None:
            return scope if isinstance(scope, _Evidence) else None
        outer = scopes[:position]
        if isinstance(scope, _Kept) and _innermost(outer, instance)[1] is not None:
            raise _NotPassable(
                f"passes a request through the partial handler "
                f"`{scope.handler.name}` to a handler compiled to evidence"
            )
        scopes = outer


def _handler_substitution(
    handler: HandlerDef, static_arguments: tuple[StaticArgument, ...]
) -> StaticSubstitution:
    """Instantiate a handler's telescope at an installation.

    Parameters
    ----------
    handler : HandlerDef
        The declaration.
    static_arguments : tuple[StaticArgument, ...]
        The installation's static arguments.

    Returns
    -------
    StaticSubstitution
        The substitution of the handler's binders.
    """
    return instantiate_telescope(handler.telescope, static_arguments)


def _combined(
    first: StaticSubstitution, second: StaticSubstitution
) -> StaticSubstitution:
    """Concatenate two static substitutions, the second scoped inside the first.

    Parameters
    ----------
    first : StaticSubstitution
        The outer bindings.
    second : StaticSubstitution
        The inner bindings.

    Returns
    -------
    StaticSubstitution
        Both sets of bindings.
    """
    return StaticSubstitution(
        types=(*first.types, *second.types),
        indices=(*first.indices, *second.indices),
        effects=(*first.effects, *second.effects),
    )


def _moved(
    locals_: tuple[Local, ...], fresh: _LocalNames, renamed: dict[str, str]
) -> tuple[Local, ...]:
    """Rename the binders of code transplanted into another declaration.

    Parameters
    ----------
    locals_ : tuple[Local, ...]
        The binders.
    fresh : _LocalNames
        The destination's fresh-name supply.
    renamed : dict[str, str]
        The correspondence of old and new names, shared with the code the
        binders scope over.

    Returns
    -------
    tuple[Local, ...]
        The binders under names that occur nowhere in the destination.
    """
    return tuple(cast(Local, _relocate(local, fresh, renamed)) for local in locals_)


def _moved_computation(
    term: Computation, fresh: _LocalNames, renamed: dict[str, str]
) -> Computation:
    """Rename every local of transplanted code, as `_moved` renames binders.

    Parameters
    ----------
    term : Computation
        Closed code: every local it reads is bound in it or renamed already.
    fresh : _LocalNames
        The destination's fresh-name supply.
    renamed : dict[str, str]
        The shared correspondence of old and new names.

    Returns
    -------
    Computation
        The code under names that occur nowhere in the destination.
    """
    return cast(Computation, _relocate(term, fresh, renamed))


def _bound(binders: tuple[tuple[Local, Value], ...], body: Computation) -> Computation:
    """Bind values to locals in order, then run a computation.

    Parameters
    ----------
    binders : tuple[tuple[Local, Value], ...]
        Each local and the value it is bound to, outermost first.
    body : Computation
        The computation the locals are in scope in.

    Returns
    -------
    Computation
        The nested pure bindings around ``body``.
    """
    for local, value in reversed(binders):
        body = Bind(binder=local, first=Return(value=value), then=body)
    return body


class _Compiler:
    """Compile the tail-resumptive handlers of one module to evidence.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    """

    def __init__(self, module: QiecModule) -> None:
        self.module = module
        self.computations: dict[ComputationId, NamedComputation] = {
            item.id: item for item in module.computations
        }
        self.handlers: dict[HandlerId, HandlerDef] = {
            item.id: item for item in module.handlers
        }
        self.effects = {item.ref.id: item for item in module.effects}
        self.names = {item.name for item in module.computations}
        self.specialized: dict[_Key, NamedComputation] = {}
        self.pending: dict[_Key, NamedComputation] = {}
        self.companions: list[NamedComputation] = []
        self.inlined = 0

    def compile(self, computation: NamedComputation) -> NamedComputation:
        """Compile one computation that installs a tail-resumptive handler.

        Parameters
        ----------
        computation : NamedComputation
            The computation.

        Returns
        -------
        NamedComputation
            The computation with its tail-resumptive handlers compiled.

        Raises
        ------
        _NotPassable
            If some request, call, or function value in the region cannot
            be compiled without changing what the computation does.
        """
        fresh = _LocalNames(computation, prefix="__evidence")
        body = self._compile(computation.body, (), fresh)
        return computation.with_(body=body)

    def _compile(
        self, term: Computation, environment: _Environment, fresh: _LocalNames
    ) -> Computation:
        """Compile one term under the scopes in force.

        Parameters
        ----------
        term : Computation
            The term.
        environment : _Environment
            The handlers and masks in force, outermost first.
        fresh : _LocalNames
            The declaration's fresh-name supply.

        Returns
        -------
        Computation
            The compiled term.

        Raises
        ------
        _NotPassable
            As `compile`.
        """
        self._check_functions(term, environment)
        if isinstance(term, Return):
            return term
        if isinstance(term, Perform):
            evidence = _answering(
                environment, term.request.instance, term.request.operation
            )
            if evidence is None:
                return term
            return self._inline(term.request, evidence, fresh)
        if isinstance(term, Bind):
            first = self._compile(term.first, environment, fresh)
            if (
                isinstance(term.first, Perform)
                and isinstance(first, Return)
                and isinstance(first.value, Var | LiteralValue)
            ):
                # The left identity law: a reply that is already a value
                # takes the binder's place, as ordinary discharge does.
                return self._compile(
                    _replaced(term.then, term.binder, first.value), environment, fresh
                )
            return term.with_(
                first=first,
                then=self._compile(term.then, environment, fresh),
            )
        if isinstance(term, If):
            return term.with_(
                then=self._compile(term.then, environment, fresh),
                otherwise=self._compile(term.otherwise, environment, fresh),
            )
        if isinstance(term, Case):
            return term.with_(
                branches=tuple(
                    branch.with_(body=self._compile(branch.body, environment, fresh))
                    for branch in term.branches
                )
            )
        if isinstance(term, VariantCase | SumCase):
            return term.with_(
                branches=tuple(
                    branch.with_(body=self._compile(branch.body, environment, fresh))
                    for branch in term.branches
                )
            )
        if isinstance(term, VariantSplit):
            return term.with_(
                left=term.left.with_(
                    body=self._compile(term.left.body, environment, fresh)
                ),
                right=term.right.with_(
                    body=self._compile(term.right.body, environment, fresh)
                ),
            )
        if isinstance(term, LetRec):
            return term.with_(body=self._compile(term.body, environment, fresh))
        if isinstance(term, NewInstance | WithTraceAddresses | Traverse | Loop):
            return term.with_(body=self._compile(term.body, environment, fresh))
        if isinstance(term, Mask):
            _, scope = _innermost(environment, term.instance)
            inner = self._compile(
                term.body, (*environment, _Masked(instance=term.instance)), fresh
            )
            if isinstance(scope, _Evidence):
                return inner
            return term.with_(body=inner)
        if isinstance(term, Handle):
            return self._install(term, environment, fresh)
        if isinstance(term, Call):
            return self._call(term, environment)
        if isinstance(term, Apply):
            return term
        if isinstance(
            term,
            ApplyPure | CallAddress | InstanceAddress | HandlerReturnAddress | Resume,
        ):
            return term
        raise _NotPassable(f"contains the unsupported term {type(term).__name__}")

    def _check_functions(self, term: Computation, environment: _Environment) -> None:
        """Refuse a function value whose body needs evidence in scope.

        A function value can be applied after the handler that would answer
        its requests is gone, or inside another one, so its requests are
        answered where it is applied, not where it is built.

        Parameters
        ----------
        term : Computation
            The term whose values are searched.
        environment : _Environment
            The scopes in force.

        Raises
        ------
        _NotPassable
            If a function value or a function application has a row naming an
            instance whose request would reach evidence.
        """
        rows: list[EffectRow] = []
        if isinstance(term, Apply):
            rows.append(term.effects)
        functions = list(_function_values(term))
        if isinstance(term, LetRec):
            functions.extend(binding.function for binding in term.bindings)
        for function in functions:
            if isinstance(function.result_type, FunctionType):
                rows.append(function.result_type.effects)
        if isinstance(term, Call):
            rows.append(EffectRow(tail=term.effects.tail))
        for row in rows:
            for entry in row.entries:
                position, scope = _innermost(environment, entry.instance)
                if isinstance(scope, _Evidence) and position >= 0:
                    raise _NotPassable(
                        f"applies a function value that requests `{entry.instance}`, "
                        f"which the handler `{scope.handler.name}` would answer as evidence"
                    )
            if row.tail is not None:
                for instance in _evidence_instances(environment):
                    if instance not in row.tail.lacks:
                        raise _NotPassable(
                            f"reaches instance `{instance}`, which is compiled to "
                            f"evidence, through the open row `{row.tail.name}`, whose "
                            f"requests are known only where it is instantiated"
                        )

    def _inline(
        self, request: EffectRequest, evidence: _Evidence, fresh: _LocalNames
    ) -> Computation:
        """The clause code that answers one request, inlined at it.

        Parameters
        ----------
        request : EffectRequest
            The request.
        evidence : _Evidence
            The evidence that answers it.
        fresh : _LocalNames
            The declaration's fresh-name supply.

        Returns
        -------
        Computation
            The request's arguments bound in order, then the clause's
            parameters and the handler's, then the clause's reply.
        """
        handler = evidence.handler
        clause = handler.clause(request.operation)
        assert clause is not None and clause.body is not None
        reply = _tail_reply(clause.body, handler.parameters)
        assert reply is not None
        effect = self.effects[handler.effect.id]
        operation = effect.operation(request.operation)
        substitution = _combined(
            _handler_substitution(handler, evidence.static_arguments),
            instantiate_telescope(operation.telescope, request.static_arguments),
        )
        reply = substitute_computation(reply, substitution)
        # A clause parameter given a local, and every handler parameter,
        # reads that local directly; only a computed argument is bound.
        renamed: dict[str, str] = {}
        bound: list[tuple[Local, Value]] = []
        for parameter, argument in zip(
            clause.parameters, request.arguments, strict=True
        ):
            typed = parameter.with_(type=substitute_type(parameter.type, substitution))
            if isinstance(argument, Var) and argument.local.type == typed.type:
                renamed[parameter.name] = argument.local.name
            else:
                bound.append((_moved((typed,), fresh, renamed)[0], argument))
        for parameter, local in zip(
            handler.parameters, evidence.parameters, strict=True
        ):
            renamed[parameter.name] = local.name
        reply = _reply_typed(
            self._rescoped(_moved_computation(reply, fresh, renamed)),
            request.result_type,
        )
        return _bound(tuple(bound), reply)

    def _rescoped(self, term: Computation) -> Computation:
        """Give the case analyses of inlined clause code fresh static scopes.

        A clause inlined at two requests would otherwise repeat its case
        branches' scopes in one body, and the kernel requires them fresh.

        Parameters
        ----------
        term : Computation
            Inlined clause code.

        Returns
        -------
        Computation
            The code with every case branch under a scope of its own.

        Raises
        ------
        _NotPassable
            If a branch binds static arguments, whose variables are tied to
            the scope that binds them.
        """
        if isinstance(term, Case):
            branches = []
            for branch in term.branches:
                if branch.static_arguments:
                    raise _NotPassable(
                        "inlines a clause whose case analysis binds static arguments"
                    )
                self.inlined += 1
                branches.append(
                    branch.with_(
                        scope=StaticScopeId.derive(
                            "evidence-inline", str(branch.scope), self.inlined
                        ),
                        body=self._rescoped(branch.body),
                    )
                )
            return term.with_(branches=tuple(branches))
        if isinstance(term, Bind):
            return term.with_(
                first=self._rescoped(term.first), then=self._rescoped(term.then)
            )
        if isinstance(term, If):
            return term.with_(
                then=self._rescoped(term.then), otherwise=self._rescoped(term.otherwise)
            )
        return term

    def _install(
        self, term: Handle, environment: _Environment, fresh: _LocalNames
    ) -> Computation:
        """Compile one handler installation.

        Parameters
        ----------
        term : Handle
            The installation.
        environment : _Environment
            The scopes in force.
        fresh : _LocalNames
            The declaration's fresh-name supply.

        Returns
        -------
        Computation
            The handled computation compiled with the handler as evidence,
            then the return clause, or the installation kept with its body
            compiled.

        Raises
        ------
        _NotPassable
            If a kept handler forwards to, or performs requests answered
            by, a handler compiled to evidence.
        """
        handler = self.handlers[term.handler]
        if not is_tail_resumptive(handler):
            for entry in handler.introduced.entries:
                position, scope = _innermost(environment, entry.instance)
                if isinstance(scope, _Evidence) and position >= 0:
                    raise _NotPassable(
                        f"keeps the handler `{handler.name}`, whose clauses request "
                        f"an instance compiled to evidence"
                    )
            kept = _Kept(instance=term.instance, handler=handler)
            return term.with_(
                computation=self._compile(term.computation, (*environment, kept), fresh)
            )
        substitution = _handler_substitution(handler, term.static_arguments)
        parameters = tuple(
            fresh.fresh(substitute_type(parameter.type, substitution))
            for parameter in handler.parameters
        )
        evidence = _Evidence(
            instance=term.instance,
            handler=handler,
            static_arguments=term.static_arguments,
            parameters=parameters,
        )
        body = self._compile(term.computation, (*environment, evidence), fresh)
        clause = handler.return_clause
        if clause is not None:
            renamed: dict[str, str] = {}
            binder = _moved(
                (
                    clause.binder.with_(
                        type=substitute_type(clause.binder.type, substitution)
                    ),
                ),
                fresh,
                renamed,
            )[0]
            handler_parameters = _moved(
                tuple(
                    parameter.with_(type=substitute_type(parameter.type, substitution))
                    for parameter in handler.parameters
                ),
                fresh,
                renamed,
            )
            returned = self._rescoped(
                _moved_computation(
                    substitute_computation(clause.body, substitution), fresh, renamed
                )
            )
            body = Bind(
                binder=binder,
                first=body,
                then=_bound(
                    tuple(
                        (parameter, Var(local=local))
                        for parameter, local in zip(
                            handler_parameters, parameters, strict=True
                        )
                    ),
                    returned,
                ),
            )
        return _bound(tuple(zip(parameters, term.arguments, strict=True)), body)

    def _call(self, term: Call, environment: _Environment) -> Computation:
        """Compile one call, specializing the callee to the evidence it reaches.

        Parameters
        ----------
        term : Call
            The call.
        environment : _Environment
            The scopes in force.

        Returns
        -------
        Computation
            The call itself when none of its requests reach evidence, else a
            call of the callee specialized to that evidence, with the
            evidence's parameters as extra arguments.

        Raises
        ------
        _NotPassable
            If the evidence's static arguments mention a static variable,
            or the specialized callee would make an outward request.
        """
        active: list[_Evidence] = []
        for entry in term.effects.entries:
            position, scope = _innermost(environment, entry.instance)
            if isinstance(scope, _Evidence) and position >= 0:
                active.append(scope)
        if not active:
            return term
        for evidence in active:
            if not _closed(evidence.static_arguments):
                raise _NotPassable(
                    f"specializes `{term.name}` to the handler "
                    f"`{evidence.handler.name}` at static arguments that mention a "
                    f"static variable",
                    term.origin,
                )
        companion = self._specialize(self.computations[term.callee], tuple(active))
        handled = {evidence.instance for evidence in active}
        return Call(
            callee=companion.id,
            name=companion.name,
            static_arguments=term.static_arguments,
            arguments=(
                *term.arguments,
                *(
                    Var(local=local)
                    for evidence in active
                    for local in evidence.parameters
                ),
            ),
            result_type=term.result_type,
            effects=_without(term.effects, handled),
            origin=term.origin,
        )

    def _specialize(
        self, callee: NamedComputation, active: tuple[_Evidence, ...]
    ) -> NamedComputation:
        """The callee specialized to a tuple of evidence.

        Parameters
        ----------
        callee : NamedComputation
            The called computation.
        active : tuple[_Evidence, ...]
            The evidence its requests reach.

        Returns
        -------
        NamedComputation
            The companion: the callee with the evidence's parameters as
            extra value parameters and its body compiled under them.

        Raises
        ------
        _NotPassable
            If the companion would make an outward request, whose address
            would carry the companion's call frame.
        """
        key = (callee.id, tuple(evidence.key() for evidence in active))
        known = self.specialized.get(key) or self.pending.get(key)
        if known is not None:
            return known
        fresh = _LocalNames(callee, prefix="__evidence")
        environment: list[_Scope] = []
        extra: list[Local] = []
        for evidence in active:
            locals_ = tuple(fresh.fresh(local.type) for local in evidence.parameters)
            extra.extend(locals_)
            environment.append(evidence.with_(parameters=locals_))
        handled = {evidence.instance for evidence in active}
        residual = _without(callee.type.effects, handled)
        if residual.entries or residual.tail is not None:
            raise _NotPassable(
                f"specializes `{callee.name}`, which also requests "
                f"{', '.join(sorted(str(entry.instance) for entry in residual.entries)) or 'an open row'} "
                f"outside the evidence, so its requests would be addressed under a "
                f"new call frame",
                callee.origin,
            )
        name = self._name(callee, active)
        identity = ComputationId.derive(
            "evidence", str(callee.id), *(part for e in active for part in e.key())
        )
        companion = NamedComputation(
            id=identity,
            name=name,
            telescope=callee.telescope,
            parameters=(*callee.parameters, *extra),
            body=callee.body,
            type=ComputationType(effects=residual, result=callee.type.result),
            origin=callee.origin,
            predicates=callee.predicates,
        )
        self.pending[key] = companion
        body = self._compile(callee.body, tuple(environment), fresh)
        companion = companion.with_(body=body)
        del self.pending[key]
        self.specialized[key] = companion
        self.companions.append(companion)
        return companion

    def _name(self, callee: NamedComputation, active: tuple[_Evidence, ...]) -> str:
        """A fresh name for a specialized callee.

        Parameters
        ----------
        callee : NamedComputation
            The called computation.
        active : tuple[_Evidence, ...]
            The evidence it is specialized to.

        Returns
        -------
        str
            ``callee.under.h1.h2``, numbered when that name is taken.
        """
        segments = tuple(
            "".join(
                character if character.isalnum() or character == "_" else "_"
                for character in local_segment(evidence.handler.name)
            )
            for evidence in active
        )
        base = member_name(callee.name, "under", *segments)
        name = base
        ordinal = 1
        while name in self.names:
            ordinal += 1
            name = member_name(base, f"v{ordinal}")
        self.names.add(name)
        return name


def _function_values(term: Computation) -> tuple[Lambda, ...]:
    """The function values written in a term's own values.

    Parameters
    ----------
    term : Computation
        The term, whose value positions are searched; nested computations
        and the bodies of the functions found are not.

    Returns
    -------
    tuple[Lambda, ...]
        Every function value found.
    """
    found: list[Lambda] = []
    queue = list(_children(term))
    while queue:
        item = queue.pop()
        if isinstance(item, Lambda):
            found.append(item)
        elif isinstance(item, tuple):
            queue.extend(item)
        elif isinstance(item, QiecModel) and not isinstance(item, _UNSEARCHED):
            queue.extend(_children(item))
    return tuple(found)


def _without(row: EffectRow, instances: set[EffectInstanceId]) -> EffectRow:
    """A row with some explicit instances removed.

    Parameters
    ----------
    row : EffectRow
        The row.
    instances : set[EffectInstanceId]
        The instances to remove.

    Returns
    -------
    EffectRow
        The row without those entries, keeping its tail.
    """
    return EffectRow(
        entries=tuple(
            entry for entry in row.entries if entry.instance not in instances
        ),
        tail=row.tail,
    )


def _installs_tail_resumptive(
    computation: NamedComputation, handlers: Mapping[HandlerId, HandlerDef]
) -> bool:
    """Whether a computation installs a handler that evidence passing compiles.

    Parameters
    ----------
    computation : NamedComputation
        The computation.
    handlers : Mapping[HandlerId, HandlerDef]
        The module's handlers.

    Returns
    -------
    bool
        True when some ``handle`` in its body installs a tail-resumptive
        handler.
    """
    return any(
        isinstance(node, Handle) and is_tail_resumptive(handlers[node.handler])
        for node in _descendants(computation.body)
    )


def pass_evidence(module: QiecModule) -> EvidencePassing:
    """Compile every tail-resumptive handler of a module by evidence passing.

    Each computation that installs a tail-resumptive handler is compiled
    as a whole: every such installation becomes bound parameters and
    inlined clause code, and other installations stay. A computation for
    which some request, call, or function value cannot be compiled is left
    as it is, with the reason.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    EvidencePassing
        The compiled module, the rewrites, and the obstacles.
    """
    handlers = {item.id: item for item in module.handlers}
    compiler = _Compiler(module)
    computations: list[NamedComputation] = []
    rewrites: list[EvidenceRewrite] = []
    obstacles: list[EvidenceObstacle] = []
    for computation in module.computations:
        if not _installs_tail_resumptive(computation, handlers):
            computations.append(computation)
            continue
        before = len(compiler.companions)
        specialized = dict(compiler.specialized)
        try:
            compiled = compiler.compile(computation)
        except _NotPassable as error:
            del compiler.companions[before:]
            compiler.specialized = specialized
            compiler.pending.clear()
            obstacles.append(
                EvidenceObstacle(
                    computation=computation.name,
                    reason=error.reason,
                    origin=error.origin,
                )
            )
            computations.append(computation)
            continue
        computations.append(compiled)
        installed = tuple(
            dict.fromkeys(
                item.handler
                for item in _installations(computation.body)
                if is_tail_resumptive(handlers[item.handler])
            )
        )
        rewrites.append(
            EvidenceRewrite(
                computation=computation.id,
                handlers=installed,
                companions=tuple(item.id for item in compiler.companions[before:]),
            )
        )
    if not rewrites:
        return EvidencePassing(module=module, obstacles=tuple(obstacles))
    return EvidencePassing(
        module=module.with_(computations=(*computations, *compiler.companions)),
        rewrites=tuple(rewrites),
        obstacles=tuple(obstacles),
    )


def _installations(body: Computation) -> tuple[Handle, ...]:
    """Every handler installation in a body, outermost first.

    Parameters
    ----------
    body : Computation
        The body.

    Returns
    -------
    tuple[Handle, ...]
        The installations.
    """
    return tuple(node for node in _descendants(body) if isinstance(node, Handle))


def continuation_captures(module: QiecModule) -> tuple[ContinuationCapture, ...]:
    """Every term of a module's computations that can capture a continuation.

    A request captures the continuation up to the authored handler that
    answers it, and a resumption reinstates one. A module with no
    authored installation and no resumption in any computation captures
    none: every request it makes is answered by a foreign provider or
    leaves the module, and every clause it runs is inlined code.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    tuple[ContinuationCapture, ...]
        One record per authored installation and per resumption, in
        computation order.
    """
    handlers = {item.id: item for item in module.handlers}
    found: list[ContinuationCapture] = []
    for computation in module.computations:
        for item in _descendants(computation.body):
            if isinstance(item, Handle):
                handler = handlers[item.handler]
                if handler.implementation == "authored":
                    found.append(
                        ContinuationCapture(
                            computation=computation.name,
                            kind="handle",
                            handler=handler.name,
                        )
                    )
            elif isinstance(item, Resume):
                found.append(
                    ContinuationCapture(computation=computation.name, kind="resume")
                )
    return tuple(found)


__all__ = [
    "ContinuationCapture",
    "EvidenceObstacle",
    "EvidencePassing",
    "EvidenceRewrite",
    "continuation_captures",
    "evidence_obstacle",
    "is_tail_resumptive",
    "pass_evidence",
    "resumes_in_tail",
]
