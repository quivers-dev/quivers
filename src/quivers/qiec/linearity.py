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

from collections.abc import Iterator, Mapping
from typing import cast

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
from quivers.qiec.module import QiecModule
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
    Computation,
    Handle,
    Lambda,
    Perform,
    Resume,
)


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


def _installations(term: QiecModel) -> Iterator[Handle]:
    """Every handler installation in a term.

    Parameters
    ----------
    term : QiecModel
        The term.

    Yields
    ------
    Handle
        Each installation, function bodies included.
    """
    pending = [term]
    while pending:
        node = pending.pop()
        if isinstance(node, Handle):
            yield node
        pending.extend(_children(node))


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


def control_flow_violations(
    computations: Mapping[ComputationId, tuple[str, Computation]],
    handlers: Mapping[HandlerId, HandlerDef],
    operations: Mapping[OperationId, str],
) -> tuple[LinearityViolation, ...]:
    """Every multi-shot installation that can copy an unspent one-shot token.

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
        clause in its extent that requests an operation it may resume more
        than once.
    """
    installed: dict[ComputationId, frozenset[HandlerId]] = {}

    def reached(body: Computation) -> frozenset[HandlerId]:
        found = {item.handler for item in _installations(body)}
        seen: set[ComputationId] = set()
        pending = list(_callees(body))
        while pending:
            identity = pending.pop()
            if identity in seen or identity not in computations:
                continue
            seen.add(identity)
            if identity not in installed:
                installed[identity] = frozenset(
                    item.handler for item in _installations(computations[identity][1])
                )
            found.update(installed[identity])
            pending.extend(_callees(computations[identity][1]))
        return frozenset(found)

    violations: list[LinearityViolation] = []
    for name, body in computations.values():
        for installation in _installations(body):
            multi = handlers[installation.handler]
            copied = {
                clause.operation: clause
                for clause in multi.clauses
                if is_multi_shot(clause.grade)
            }
            if not copied:
                continue
            for inner in sorted(reached(installation.computation), key=str):
                one = handlers[inner]
                for clause, requests in _one_shot_requests(one):
                    hit = sorted(
                        operation
                        for operation in copied
                        if (installation.instance, operation) in requests
                        or (installation.instance, None) in requests
                    )
                    if hit:
                        violations.append(
                            LinearityViolation(
                                computation=name,
                                multi_shot=multi.name,
                                instance=installation.instance,
                                operations=tuple(
                                    operations.get(item, str(item)) for item in hit
                                ),
                                one_shot=one.name,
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
