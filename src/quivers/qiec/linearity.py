"""Control-flow linearity: one-shot resumptions under multi-shot handlers.

A clause of grade ``1`` or ``aff`` holds a one-shot resumption token from
the moment its request arrives until it resumes. If, while the token is
unspent, the clause makes a request that a multi-shot handler answers (a
clause of grade ``omega``, or an interval whose upper bound is at least
two), that handler may resume the rest of the clause more than once, and
every copy of the rest holds the same token. The reference machine then
refuses the second invocation at run time. Following the control-flow
linearity of Tang, Hillerström, Lindley, and Morris [@tang2024soundly],
`module_linearity` tracks which requests each one-shot clause makes
before it resumes and reports every installation of a multi-shot handler
that such a clause can reach, before anything runs;
`require_control_flow_linearity` refuses a module that has one.

The analysis is sound and incomplete, so it is a report and an opt-in
requirement rather than a rule of the kernel. A request counts as reaching
the multi-shot handler when the one-shot handler is installed anywhere in
the multi-shot handler's extent, lexically or through calls; an
intervening handler of the same instance could answer it first. And a
copy that aborts before it resumes spends nothing, so a module whose
copies all abort but one runs on the reference machine although the
analysis reports it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.checking import KernelError
from quivers.qiec.effects import (
    EffectRow,
    HandlerClauseDef,
    HandlerDef,
    ResumptionGrade,
    ResumptionInterval,
)
from quivers.qiec.identifiers import (
    ComputationId,
    EffectInstanceId,
    HandlerId,
    OperationId,
)
from quivers.qiec.terms import (
    Apply,
    Bind,
    Call,
    Case,
    Computation,
    Handle,
    If,
    Lambda,
    LiteralValue,
    Local,
    Mask,
    NewInstance,
    Perform,
    PrimitiveApplication,
    Resume,
    Return,
    Value,
    Var,
    WithTraceAddresses,
)

if TYPE_CHECKING:
    from quivers.qiec.module import QiecModule


class LinearityViolation(QiecModel):
    """A one-shot clause whose unspent resumption a multi-shot handler copies.

    Parameters
    ----------
    computation
        The computation that installs the multi-shot handler.
    multi_shot
        The multi-shot handler's name.
    instance
        The instance it handles.
    operations
        The operations whose clauses may resume more than once.
    one_shot
        The handler whose one-shot clause makes the request.
    clause
        The name of that clause's operation.
    """

    computation: str
    multi_shot: str
    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    operations: tuple[str, ...]
    one_shot: str
    clause: str

    def message(self) -> str:
        """The diagnostic.

        Returns
        -------
        str
            Which clause, which request, and which handler copies it.
        """
        return (
            f"computation {self.computation!r} installs {self.multi_shot!r}, which "
            f"may resume `{', '.join(self.operations)}` more than once, around the "
            f"handler {self.one_shot!r}, whose one-shot clause `{self.clause}` "
            f"makes such a request before it resumes; each copy of the rest of "
            f"that clause would hold the same one-shot resumption"
        )


def is_multi_shot(grade: ResumptionGrade | ResumptionInterval) -> bool:
    """Whether a clause grade lets a clause resume more than once.

    Parameters
    ----------
    grade : ResumptionGrade | ResumptionInterval
        The declared grade.

    Returns
    -------
    bool
        True for ``omega`` and for an interval whose upper bound is at
        least two.
    """
    if isinstance(grade, ResumptionInterval):
        return grade.maximum >= 2
    return grade is ResumptionGrade.UNRESTRICTED


def is_one_shot(grade: ResumptionGrade | ResumptionInterval) -> bool:
    """Whether a clause holds a one-shot resumption token.

    Parameters
    ----------
    grade : ResumptionGrade | ResumptionInterval
        The declared grade.

    Returns
    -------
    bool
        True for grades ``1`` and ``aff``.
    """
    return grade in (ResumptionGrade.LINEAR, ResumptionGrade.AFFINE)


type _Request = tuple[EffectInstanceId, OperationId | None]
"""An instance and an operation, or ``None`` for any operation of it."""


def _children(node: QiecModel) -> Iterator[QiecModel]:
    """The kernel nodes in one node's fields.

    Parameters
    ----------
    node : QiecModel
        The node.

    Yields
    ------
    QiecModel
        Each child node, flattening tuples.
    """
    for name in type(node).__field_specs__:
        value = getattr(node, name)
        if isinstance(value, QiecModel):
            yield value
        elif isinstance(value, tuple):
            queue = list(value)
            while queue:
                item = queue.pop()
                if isinstance(item, QiecModel):
                    yield item
                elif isinstance(item, tuple):
                    queue.extend(item)


def _row_requests(row: EffectRow) -> Iterator[_Request]:
    """The requests a row allows: any operation of each explicit instance.

    Parameters
    ----------
    row : EffectRow
        The row.

    Yields
    ------
    tuple[EffectInstanceId, None]
        Each instance, with any operation.
    """
    for entry in row.entries:
        yield entry.instance, None


def _requests(term: QiecModel) -> Iterator[_Request]:
    """Every request a term can make, directly or through calls.

    Parameters
    ----------
    term : QiecModel
        The term.

    Yields
    ------
    tuple[EffectInstanceId, OperationId | None]
        Each request; a call or application contributes every instance of
        its row.
    """
    pending = [term]
    while pending:
        node = pending.pop()
        if isinstance(node, Perform):
            yield node.request.instance, node.request.operation
        elif isinstance(node, Call | Apply):
            yield from _row_requests(node.effects)
        if isinstance(node, Lambda):
            continue
        pending.extend(_children(node))


def _resumes(term: QiecModel) -> bool:
    """Whether a resumption occurs in a term.

    Parameters
    ----------
    term : QiecModel
        The term.

    Returns
    -------
    bool
        True when some subterm is a ``resume``.
    """
    pending = [term]
    while pending:
        node = pending.pop()
        if isinstance(node, Resume):
            return True
        pending.extend(_children(node))
    return False


def unspent_requests(body: Computation) -> frozenset[_Request]:
    """The requests a clause can make while its resumption is unspent.

    A request sequenced after a binding whose computation resumes on
    every path is made with the token spent. Everything else, including
    a request in a branch that has not yet resumed, counts.

    Parameters
    ----------
    body : Computation
        The clause body.

    Returns
    -------
    frozenset[tuple[EffectInstanceId, OperationId | None]]
        The requests, ``None`` standing for any operation of an instance
        a call's row names.
    """
    found: set[_Request] = set()
    pending: list[Computation] = [body]
    while pending:
        term = pending.pop()
        if isinstance(term, Bind):
            pending.append(term.first)
            if not _resumes(term.first):
                pending.append(term.then)
            continue
        if isinstance(term, Resume):
            continue
        if isinstance(term, Perform):
            found.add((term.request.instance, term.request.operation))
            continue
        if isinstance(term, Call | Apply):
            found.update(_row_requests(term.effects))
            continue
        for child in _children(term):
            if isinstance(child, Computation.__value__):
                pending.append(cast(Computation, child))
            else:
                found.update(_requests(child))
    return frozenset(found)


def _one_shot_requests(
    handler: HandlerDef,
) -> Iterator[tuple[HandlerClauseDef, frozenset[_Request]]]:
    """Each one-shot clause of a handler and its unspent requests.

    Parameters
    ----------
    handler : HandlerDef
        The handler.

    Yields
    ------
    tuple[HandlerClauseDef, frozenset[...]]
        The clause and the requests it makes before it resumes.
    """
    for clause in handler.clauses:
        if clause.body is not None and is_one_shot(clause.grade):
            requests = unspent_requests(clause.body)
            if requests:
                yield clause, requests


class _Unknown:
    """A value the analysis does not know."""


_UNKNOWN = _Unknown()

type _Constant = bool | int | float | None
type _Abstract = _Constant | _Unknown
type _Env = Mapping[str, _Abstract]

_FOLDED: Mapping[str, Callable[..., _Constant]] = {
    "add_real": lambda a, b: a + b,
    "add_int": lambda a, b: a + b,
    "sub_real": lambda a, b: a - b,
    "sub_int": lambda a, b: a - b,
    "mul_real": lambda a, b: a * b,
    "mul_int": lambda a, b: a * b,
    "neg_real": lambda a: -a,
    "neg_int": lambda a: -a,
    "lt_real": lambda a, b: a < b,
    "lt_int": lambda a, b: a < b,
    "strict_lt_real": lambda a, b: a < b,
    "le_real": lambda a, b: a <= b,
    "le_int": lambda a, b: a <= b,
    "gt_real": lambda a, b: a > b,
    "gt_int": lambda a, b: a > b,
    "ge_real": lambda a, b: a >= b,
    "ge_int": lambda a, b: a >= b,
    "eq_real": lambda a, b: a == b,
    "eq_int": lambda a, b: a == b,
    "eq_bool": lambda a, b: a == b,
    "and": lambda a, b: a and b,
    "or": lambda a, b: a or b,
    "not": lambda a: not a,
}
"""The primitives the analysis evaluates on known scalar operands."""


def _value(value: Value, env: _Env) -> _Abstract:
    """Evaluate a value when its operands are known scalars.

    Parameters
    ----------
    value : Value
        The value.
    env : Mapping[str, _Abstract]
        What each local is known to be.

    Returns
    -------
    _Abstract
        The scalar, or `_UNKNOWN`.
    """
    if isinstance(value, LiteralValue) and isinstance(
        value.value, bool | int | float | None
    ):
        return value.value
    if isinstance(value, Var):
        return env.get(value.local.name, _UNKNOWN)
    if isinstance(value, PrimitiveApplication) and value.name in _FOLDED:
        operands = [_value(item, env) for item in value.arguments]
        if any(isinstance(item, _Unknown) for item in operands):
            return _UNKNOWN
        return _FOLDED[value.name](*operands)
    return _UNKNOWN


type _Stack = tuple[tuple[EffectInstanceId, HandlerDef], ...]
"""Handlers installed around a point, outermost first."""

type _Pending = tuple[tuple[Local, Computation], ...]
"""The binders and continuations waiting for a term's result, outermost first."""


def _answering(request: Perform, stack: _Stack) -> HandlerClauseDef | None:
    """The clause that answers a request made in a clause body, if known.

    Parameters
    ----------
    request : Perform
        The request, made in a clause body.
    stack : _Stack
        The handlers lexically installed around the clause's handler,
        outermost first; the request is answered outside that handler.

    Returns
    -------
    HandlerClauseDef or None
        The clause of the first handler of the instance outward that has a
        clause for the operation, or ``None`` when no such handler is known
        here, in which case the request may resume with any value.
    """
    for instance, handler in reversed(stack):
        if instance != request.request.instance:
            continue
        clause = handler.clause(request.request.operation)
        if clause is not None:
            return clause
    return None


def _reaches(
    term: Computation, env: _Env, pending: _Pending, stack: _Stack, fuel: list[int]
) -> bool:
    """Whether some path from a term reaches the clause's resumption.

    Parameters
    ----------
    term : Computation
        The term about to run.
    env : Mapping[str, _Abstract]
        What each local is known to be.
    pending : _Pending
        The continuations its result flows into.
    stack : _Stack
        The handlers around the clause's handler.
    fuel : list[int]
        A shared step budget; exhausting it answers yes.

    Returns
    -------
    bool
        False only when every path returns or aborts before resuming.
    """
    fuel[0] -= 1
    if fuel[0] < 0:
        return True

    def resumed_with(result: _Abstract) -> bool:
        if not pending:
            return False
        binder, then = pending[-1]
        return _reaches(then, {**env, binder.name: result}, pending[:-1], stack, fuel)

    if isinstance(term, Resume):
        return True
    if isinstance(term, Return):
        return resumed_with(_value(term.value, env))
    if isinstance(term, Bind):
        return _reaches(
            term.first, env, (*pending, (term.binder, term.then)), stack, fuel
        )
    if isinstance(term, Perform):
        clause = _answering(term, stack)
        if clause is None or clause.body is None:
            return resumed_with(_UNKNOWN)
        if clause.grade is ResumptionGrade.ZERO:
            return False
        # The continuation runs once per shot of the clause that answers
        # the request, with the value that shot resumes with.
        bound = {
            parameter.name: _value(argument, env)
            for parameter, argument in zip(
                clause.parameters, term.request.arguments, strict=False
            )
        }
        return any(
            resumed_with(shot)
            for path in _shot_paths(clause.body, bound, fuel)
            for shot in path
        )
    if isinstance(term, If):
        condition = _value(term.condition, env)
        if isinstance(condition, bool):
            return _reaches(
                term.then if condition else term.otherwise, env, pending, stack, fuel
            )
        return _reaches(term.then, env, pending, stack, fuel) or _reaches(
            term.otherwise, env, pending, stack, fuel
        )
    if isinstance(term, Case):
        return any(
            _reaches(branch.body, env, pending, stack, fuel) for branch in term.branches
        )
    if isinstance(term, Handle):
        return _reaches(term.computation, env, pending, stack, fuel)
    if isinstance(term, NewInstance | Mask | WithTraceAddresses):
        return _reaches(term.body, env, pending, stack, fuel)
    return resumed_with(_UNKNOWN)


def _shot_paths(term: Computation, env: _Env, fuel: list[int]) -> list[list[_Abstract]]:
    """The values each path of a multi-shot clause resumes with, in order.

    Parameters
    ----------
    term : Computation
        The clause body.
    env : Mapping[str, _Abstract]
        What each local is known to be.
    fuel : list[int]
        A shared step budget.

    Returns
    -------
    list[list[_Abstract]]
        One list per path. A form the analysis does not follow counts as
        two shots of unknown value, which is the most a path can cost.
    """
    fuel[0] -= 1
    if fuel[0] < 0:
        return [[_UNKNOWN, _UNKNOWN]]
    if isinstance(term, Resume):
        return [[_value(term.value, env)]]
    if isinstance(term, Return | Perform | Call):
        return [[]]
    if isinstance(term, Bind):
        first = term.first
        if isinstance(first, Resume):
            heads = [[_value(first.value, env)]]
            bound: _Abstract = _UNKNOWN
        elif _resumes(first):
            return [[_UNKNOWN, _UNKNOWN]]
        else:
            heads = [[]]
            bound = _value(first.value, env) if isinstance(first, Return) else _UNKNOWN
        tails = _shot_paths(term.then, {**env, term.binder.name: bound}, fuel)
        return [head + tail for head in heads for tail in tails]
    if isinstance(term, If):
        condition = _value(term.condition, env)
        if isinstance(condition, bool):
            return _shot_paths(term.then if condition else term.otherwise, env, fuel)
        return _shot_paths(term.then, env, fuel) + _shot_paths(
            term.otherwise, env, fuel
        )
    if isinstance(term, Case):
        return [
            path
            for branch in term.branches
            for path in _shot_paths(branch.body, env, fuel)
        ]
    return [[_UNKNOWN, _UNKNOWN]] if _resumes(term) else [[]]


type _Site = tuple[HandlerDef, _Stack]
"""A one-shot handler installation and the handlers around it, outermost first."""


def _sites(
    term: Computation, stack: _Stack, handlers: Mapping[HandlerId, HandlerDef]
) -> Iterator[tuple[Handle, _Stack]]:
    """Every installation in a body with the installations around it.

    Parameters
    ----------
    term : Computation
        The body.
    stack : _Stack
        The installations around the body, outermost first.
    handlers : Mapping[HandlerId, HandlerDef]
        The module's handlers.

    Yields
    ------
    tuple[Handle, _Stack]
        Each installation and the stack it is installed under.
    """
    pending: list[tuple[QiecModel, _Stack]] = [(term, stack)]
    while pending:
        node, around = pending.pop()
        inner = around
        if isinstance(node, Handle):
            yield node, around
            inner = (*around, (node.instance, handlers[node.handler]))
        for child in _children(node):
            pending.append((child, inner))


def _requests_and_continuations(
    term: Computation, pending: _Pending
) -> Iterator[tuple[Perform | Call | Apply, _Pending]]:
    """Every request a one-shot clause makes before it resumes.

    Parameters
    ----------
    term : Computation
        The clause body, or a part of it.
    pending : _Pending
        The continuations the part's result flows into.

    Yields
    ------
    tuple[Perform | Call | Apply, _Pending]
        Each request, call, or application on a path before the
        resumption, with the continuations its result flows into.
    """
    if isinstance(term, Perform | Call | Apply):
        yield term, pending
    elif isinstance(term, Bind):
        yield from _requests_and_continuations(
            term.first, (*pending, (term.binder, term.then))
        )
        if not _resumes(term.first):
            yield from _requests_and_continuations(term.then, pending)
    elif isinstance(term, If):
        yield from _requests_and_continuations(term.then, pending)
        yield from _requests_and_continuations(term.otherwise, pending)
    elif isinstance(term, Case):
        for branch in term.branches:
            yield from _requests_and_continuations(branch.body, pending)


def _copies(
    clause: Computation,
    stack: _Stack,
    instance: EffectInstanceId,
    multi: Mapping[OperationId, HandlerClauseDef],
) -> tuple[OperationId, ...]:
    """The multi-shot operations whose shots can each resume one clause.

    Parameters
    ----------
    clause : Computation
        The one-shot clause body.
    stack : _Stack
        The handlers installed around its handler, outermost first.
    instance : EffectInstanceId
        The multi-shot handler's instance.
    multi : Mapping[OperationId, HandlerClauseDef]
        The multi-shot handler's clauses that may resume more than once.

    Returns
    -------
    tuple[OperationId, ...]
        Each operation for which some path of its clause makes at least two
        shots, each of which can reach the one-shot clause's resumption.
    """
    hit: list[OperationId] = []
    for request, pending in _requests_and_continuations(clause, ()):
        if isinstance(request, Perform):
            if request.request.instance != instance:
                continue
            operations = (request.request.operation,)
        elif request.effects.contains(instance) or request.effects.tail is not None:
            operations = tuple(multi)
        else:
            continue
        for operation in operations:
            copied = multi.get(operation)
            if copied is None or copied.body is None or operation in hit:
                continue
            fuel = [4096]
            for path in _shot_paths(copied.body, {}, fuel):
                reaching = 0
                for shot in path:
                    reply = shot if isinstance(request, Perform) else _UNKNOWN
                    if pending:
                        binder, then = pending[-1]
                        resumes = _reaches(
                            then,
                            {binder.name: reply},
                            pending[:-1],
                            stack,
                            [4096],
                        )
                    else:
                        resumes = False
                    reaching += resumes
                if reaching >= 2:
                    hit.append(operation)
                    break
    return tuple(hit)


def _callees(term: QiecModel) -> Iterator[ComputationId]:
    """Every computation a term calls.

    Parameters
    ----------
    term : QiecModel
        The term.

    Yields
    ------
    ComputationId
        Each callee.
    """
    pending = [term]
    while pending:
        node = pending.pop()
        if isinstance(node, Call):
            yield node.callee
        pending.extend(_children(node))


def _canonical(stack: _Stack) -> _Stack:
    """A stack keeping only the innermost handler of each instance.

    Parameters
    ----------
    stack : _Stack
        The handlers, outermost first.

    Returns
    -------
    _Stack
        The innermost handler of each instance, in the order of those
        handlers.
    """
    kept: list[tuple[EffectInstanceId, HandlerDef]] = []
    for instance, handler in stack:
        kept = [item for item in kept if item[0] != instance]
        kept.append((instance, handler))
    return tuple(kept)


def _reached_sites(
    term: Computation,
    stack: _Stack,
    computations: Mapping[ComputationId, tuple[str, Computation]],
    handlers: Mapping[HandlerId, HandlerDef],
) -> list[_Site]:
    """Every installation a term reaches, lexically or through calls.

    A callee runs under the handlers installed around its call, so its
    installations are reported under that stack followed by their own.

    Parameters
    ----------
    term : Computation
        The term.
    stack : _Stack
        The handlers around it, outermost first.
    computations : Mapping[ComputationId, tuple[str, Computation]]
        Each computation's name and body.
    handlers : Mapping[HandlerId, HandlerDef]
        The module's handlers.

    Returns
    -------
    list[_Site]
        Each installation's handler and the stack it is installed under.
    """
    found: list[_Site] = []
    seen: set[tuple[ComputationId, _Stack]] = set()
    pending: list[tuple[QiecModel, _Stack]] = [(term, stack)]
    while pending:
        node, around = pending.pop()
        inner = around
        if isinstance(node, Handle):
            handler = handlers[node.handler]
            found.append((handler, around))
            inner = (*around, (node.instance, handler))
        elif isinstance(node, Call) and node.callee in computations:
            # Only the innermost handler of each instance decides where a
            # request goes, so a recursive callee reaches finitely many
            # canonical stacks.
            canonical = _canonical(around)
            key = (node.callee, canonical)
            if key not in seen:
                seen.add(key)
                pending.append((computations[node.callee][1], canonical))
        for child in _children(node):
            pending.append((child, inner))
    return found


def control_flow_violations(
    computations: Mapping[ComputationId, tuple[str, Computation]],
    handlers: Mapping[HandlerId, HandlerDef],
    operations: Mapping[OperationId, str],
) -> tuple[LinearityViolation, ...]:
    """Every multi-shot installation whose shots can each resume one token.

    For each installation of a handler with a multi-shot clause, and each
    one-shot clause installed in its extent (lexically or in a computation
    it calls), the analysis follows the one-shot clause from each request
    to the multi-shot instance it makes before resuming, once per value
    the multi-shot clause resumes with on one of its paths. A shot that
    takes a branch decided by a known value away from the resumption, or
    that makes a request answered by a clause of grade ``0`` before it, does
    not count. Two shots on one path that can both reach the resumption
    are a violation.

    Parameters
    ----------
    computations : Mapping[ComputationId, tuple[str, Computation]]
        Each computation's name and body.
    handlers : Mapping[HandlerId, HandlerDef]
        The module's handlers.
    operations : Mapping[OperationId, str]
        Each operation's name, for diagnostics.

    Returns
    -------
    tuple[LinearityViolation, ...]
        One record per pair of a multi-shot installation and a one-shot
        clause whose resumption two of its shots can reach.
    """
    violations: list[LinearityViolation] = []
    for name, body in computations.values():
        for installation, around in _sites(body, (), handlers):
            multi_handler = handlers[installation.handler]
            multi = {
                clause.operation: clause
                for clause in multi_handler.clauses
                if is_multi_shot(clause.grade)
            }
            if not multi:
                continue
            sites = _reached_sites(
                installation.computation,
                (*around, (installation.instance, multi_handler)),
                computations,
                handlers,
            )
            reported: set[tuple[HandlerId, OperationId]] = set()
            for handler, stack in sites:
                for clause in handler.clauses:
                    if clause.body is None or not is_one_shot(clause.grade):
                        continue
                    if (handler.id, clause.operation) in reported:
                        continue
                    hit = _copies(clause.body, stack, installation.instance, multi)
                    if not hit:
                        continue
                    reported.add((handler.id, clause.operation))
                    violations.append(
                        LinearityViolation(
                            computation=name,
                            multi_shot=multi_handler.name,
                            instance=installation.instance,
                            operations=tuple(
                                operations.get(item, str(item)) for item in hit
                            ),
                            one_shot=handler.name,
                            clause=operations.get(
                                clause.operation, str(clause.operation)
                            ),
                        )
                    )
    return tuple(violations)


def module_linearity(module: QiecModule) -> tuple[LinearityViolation, ...]:
    """Every multi-shot installation of a module that can copy a one-shot token.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    tuple[LinearityViolation, ...]
        The violations, as `control_flow_violations` finds them.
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


__all__ = [
    "LinearityViolation",
    "module_linearity",
    "require_control_flow_linearity",
    "control_flow_violations",
    "is_multi_shot",
    "is_one_shot",
    "unspent_requests",
]
