"""Share checked suffix code for a bounded scalar two-shot handler."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from typing import cast

from quivers.qiec.effects import EMPTY_ROW, HandlerDef, ResumptionGrade
from quivers.qiec.identifiers import (
    ComputationId,
    EffectInstanceId,
    HandlerId,
    OperationId,
    SiteId,
)
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.serialization import dumps
from quivers.qiec.state_specialization import _Companion, _LocalNames, _relocate
from quivers.qiec.terms import (
    Bind,
    Handle,
    LiteralValue,
    Local,
    Perform,
    PrimitiveApplication,
    Resume,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import REAL

_ARITHMETIC = frozenset(
    PRIMITIVES[name].id for name in ("add_real", "sub_real", "mul_real", "neg_real")
)
_DIV = PRIMITIVES["div_real"].id


class SharedForkUnsupported(ValueError):
    """The checked source leaves the closed shared fork fragment."""


class SharedForkLimit(SharedForkUnsupported):
    """The companion construction or dynamic shot count exceeds its limit."""


@dataclass(frozen=True, slots=True)
class SharedForkPlan:
    """The typed shared code and its original closed fork schedule.

    Parameters
    ----------
    module : QiecModule
        The validated residual module replacing only the selected body.
    source_digest : str
        The SHA-256 digest of the checked source module.
    computation : ComputationId
        The original entry preserved by the projection.
    handler : HandlerId
        The authored handler used by this projection.
    instance : EffectInstanceId
        The matching effect instance at its original installation.
    operation : OperationId
        The nominal operation invoked at every level.
    sites : tuple of SiteId
        Original request identities in source nesting order.
    companions : tuple of ComputationId
        Generated suffix bodies ordered from the first child to the leaf.
    retained_terms : int
        Occurrences of computation nodes in the entry and its companions.
    request_count, shot_count, leaf_count : int
        Counts for a complete successful native source execution. Each
        projected shot is a fresh call, including equal arguments.
    """

    module: QiecModule = field(repr=False)
    source_digest: str
    computation: ComputationId
    handler: HandlerId
    instance: EffectInstanceId
    operation: OperationId
    sites: tuple[SiteId, ...]
    companions: tuple[ComputationId, ...]
    retained_terms: int
    request_count: int
    shot_count: int
    leaf_count: int


def _literal_real(value: Value) -> bool:
    """Recognize a finite literal at the exact scalar type.

    Parameters
    ----------
    value : Value
        An operand in a checked source expression.

    Returns
    -------
    bool
        Whether the operand is a finite Real literal.
    """
    return (
        isinstance(value, LiteralValue)
        and value.type == REAL
        and (
            type(value.value) is int
            or type(value.value) is float
            and isfinite(value.value)
        )
    )


def _check_value(expression: Value, locals_: frozenset[Local]) -> None:
    """Check scope and total scalar operations of one source expression.

    Parameters
    ----------
    expression : Value
        The actual operand or return copied into a companion.
    locals_ : frozenset of Local
        Exactly the scalar locals available at its new binding position.

    Raises
    ------
    SharedForkUnsupported
        If an expression has a missing capture or an unsupported operation.
    """
    pending = [expression]
    while pending:
        value = pending.pop()
        if isinstance(value, Var) and value.local in locals_ or _literal_real(value):
            continue
        if isinstance(value, PrimitiveApplication) and value.result_type == REAL:
            if value.primitive in _ARITHMETIC:
                pending.extend(value.arguments)
                continue
            if value.primitive == _DIV:
                divisor = value.arguments[1]
                if (
                    isinstance(divisor, LiteralValue)
                    and _literal_real(divisor)
                    and divisor.value
                ):
                    pending.extend(value.arguments)
                    continue
        raise SharedForkUnsupported(
            "shared fork needs closed scalar expressions over the available Real locals"
        )


def _fork_clause(handler: HandlerDef) -> tuple[OperationId, Local, Bind]:
    """Recognize the particular two-shot authored clause and return action.

    Parameters
    ----------
    handler : HandlerDef
        The declaration installed by the checked owner.

    Returns
    -------
    tuple
        The matching operation, its Real payload binder and the two-shot body.

    Raises
    ------
    SharedForkUnsupported
        If the handler is outside the total stateless ordered fragment.
    """
    if (
        handler.implementation != "authored"
        or not handler.total
        or handler.forwards_unknown
        or handler.telescope
        or handler.parameters
        or handler.introduced != EMPTY_ROW
        or handler.input_type != REAL
        or handler.output_type != REAL
        or handler.return_clause is not None
        or len(handler.clauses) != 1
    ):
        raise SharedForkUnsupported(
            "shared fork needs a total authored stateless Real handler with implicit identity return"
        )
    (clause,) = handler.clauses
    first = clause.body
    if (
        clause.grade is not ResumptionGrade.UNRESTRICTED
        or len(clause.parameters) != 1
        or clause.parameters[0].type != REAL
        or not isinstance(first, Bind)
        or first.binder.type != REAL
        or not isinstance(first.first, Resume)
        or first.first.arguments
        or not isinstance(first.then, Bind)
        or first.then.binder.type != REAL
        or not isinstance(first.then.first, Resume)
        or first.then.first.arguments
        or not isinstance(first.then.then, Return)
    ):
        raise SharedForkUnsupported(
            "shared fork needs two ordered unrestricted resumes and a scalar return"
        )
    (payload,) = clause.parameters
    second = first.then
    if len({payload.name, first.binder.name, second.binder.name}) != 3:
        raise SharedForkUnsupported("shared fork needs distinct lexical clause binders")
    _check_value(first.first.value, frozenset({payload}))
    _check_value(cast(Resume, second.first).value, frozenset({payload, first.binder}))
    _check_value(
        cast(Return, second.then).value,
        frozenset({payload, first.binder, second.binder}),
    )
    return clause.operation, payload, first


def specialize_shared_fork(
    module: QiecModule,
    computation: ComputationId,
    *,
    max_terms: int = 2_048,
    max_shots: int = 65_534,
) -> SharedForkPlan:
    """Replace one closed scalar two-shot chain with shared typed suffixes.

    Each source request computes its payload once. The corresponding
    suffix calls the next suffix once per written resume, in lexical order,
    then runs the original clause's pure answer expression. A suffix
    parameter carries the preceding response alongside the entry's
    immutable Real parameters. A successful run executes every shot.
    The projection preserves the result and its regular scalar derivative.
    Original handled request events are internal to the source execution.

    Parameters
    ----------
    module : QiecModule
        The module with the actual named, monomorphic Real entry.
    computation : ComputationId
        The exact identity of the selected closed installation.
    max_terms : int
        A limit on computation node occurrences in the entry and companions.
    max_shots : int
        The separate limit on dynamic invocations in a successful run.

    Returns
    -------
    SharedForkPlan
        The validated residual and its nominal source and schedule evidence.

    Raises
    ------
    ValueError
        If the source identity or a positive integer budget is malformed.
    SharedForkUnsupported
        If the reachable source is outside the exact closed scalar fragment.
    SharedForkLimit
        If the retained terms or fully unfolded shot count exceeds its cap.
    """
    _validate_limit("max_terms", max_terms)
    _validate_limit("max_shots", max_shots)
    validate_module(module)
    owner = next((item for item in module.computations if item.id == computation), None)
    if owner is None:
        raise ValueError(f"unknown computation for shared fork {computation}")
    install = owner.body
    if (
        owner.telescope
        or owner.type.effects != EMPTY_ROW
        or owner.type.result != REAL
        or any(parameter.type != REAL for parameter in owner.parameters)
        or not isinstance(install, Handle)
        or install.arguments
        or install.static_arguments
    ):
        raise SharedForkUnsupported("shared fork needs one closed scalar installation")
    handler = next(item for item in module.handlers if item.id == install.handler)
    operation, payload, body = _fork_clause(handler)

    captured = frozenset(owner.parameters)
    names = {parameter.name for parameter in captured}
    available = captured
    source = install.computation
    steps: list[tuple[Local, Value, SiteId]] = []
    while isinstance(source, Bind) and isinstance(source.first, Perform):
        request = source.first.request
        origin = request.origin
        if (
            request.instance != install.instance
            or request.effect != handler.effect
            or request.operation != operation
            or request.result_type != REAL
            or request.static_arguments
            or len(request.arguments) != 1
            or source.binder.type != REAL
            or source.binder.name in names
            or origin.dynamic_path
            or origin.resumption_path
            or origin.relation != "preserve"
            or origin.parents
        ):
            raise SharedForkUnsupported(
                "shared fork needs distinct direct requests of its own operation"
            )
        _check_value(request.arguments[0], available)
        steps.append((source.binder, request.arguments[0], origin.static_site))
        names.add(source.binder.name)
        available = captured | {source.binder}
        source = source.then
    if not steps or not isinstance(source, Return):
        raise SharedForkUnsupported(
            "shared fork needs a straight request sequence and pure return"
        )
    _check_value(source.value, available)
    sites = tuple(site for _, _, site in steps)
    if len(set(sites)) != len(sites):
        raise SharedForkUnsupported(
            "shared fork requires distinct original request sites"
        )

    depth = len(steps)
    retained = 7 * depth + 1
    if retained > max_terms:
        raise SharedForkLimit(
            f"shared fork needs {retained} retained terms, exceeding {max_terms}"
        )
    if depth + 1 >= (max_shots + 2).bit_length():
        raise SharedForkLimit(f"shared fork exceeds {max_shots} dynamic shots")
    leaves = 1 << depth

    fresh = _LocalNames(owner)
    renamed: dict[str, str] = {}
    prefix = cast(Local, _relocate(payload, fresh, renamed))
    first = cast(Bind, _relocate(body, fresh, renamed))
    second = cast(Bind, first.then)
    left, right = cast(Resume, first.first), cast(Resume, second.first)
    original_ids = {item.id for item in module.computations}
    original_names = {item.name for item in module.computations}
    suffixes: list[_Companion] = []
    for level in range(1, depth + 1):
        identity = ComputationId.derive("shared-fork-v1", owner.id, handler.id, level)
        name = f"__fork_{identity.digest}"
        if identity in original_ids or name in original_names:
            raise SharedForkUnsupported(
                "shared fork companion conflicts with an existing declaration"
            )
        suffixes.append(_Companion(identity, name, REAL))
    carried = tuple(Var(local=parameter) for parameter in owner.parameters)
    projected = [
        Bind(
            binder=prefix,
            first=Return(value=operand),
            then=first.with_(
                first=suffix.call(
                    (left.value, *carried),
                    left.origin.with_(
                        structural_path=(
                            *owner.origin.structural_path,
                            "shared-fork",
                            level,
                            "left",
                        ),
                    ),
                ),
                then=second.with_(
                    first=suffix.call(
                        (right.value, *carried),
                        right.origin.with_(
                            structural_path=(
                                *owner.origin.structural_path,
                                "shared-fork",
                                level,
                                "right",
                            ),
                        ),
                    ),
                ),
            ),
        )
        for level, ((_, operand, _), suffix) in enumerate(
            zip(steps, suffixes, strict=True)
        )
    ]
    companions: tuple[NamedComputation, ...] = tuple(
        suffix.declaration(
            (step[0], *owner.parameters),
            rest,
            owner.origin.with_(
                structural_path=(*owner.origin.structural_path, "shared-fork", level),
            ),
        )
        for level, (suffix, step, rest) in enumerate(
            zip(suffixes, steps, (*projected[1:], source), strict=True), 1
        )
    )
    output = module.with_(
        computations=(
            *(
                owner.with_(body=projected[0]) if item.id == owner.id else item
                for item in module.computations
            ),
            *companions,
        )
    )
    validate_module(output)
    return SharedForkPlan(
        module=output,
        source_digest=sha256(dumps(module).encode("utf-8")).hexdigest(),
        computation=owner.id,
        handler=handler.id,
        instance=install.instance,
        operation=operation,
        sites=sites,
        companions=tuple(item.id for item in companions),
        retained_terms=retained,
        request_count=leaves - 1,
        shot_count=2 * leaves - 2,
        leaf_count=leaves,
    )


__all__ = [
    "SharedForkLimit",
    "SharedForkPlan",
    "SharedForkUnsupported",
    "specialize_shared_fork",
]
