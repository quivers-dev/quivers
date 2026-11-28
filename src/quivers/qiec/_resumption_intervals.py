"""Static isolation for native finite resumption intervals."""

from math import isfinite

from quivers.qiec.checking import KernelError
from quivers.qiec.effects import EMPTY_ROW, _has_resumption_interval
from quivers.qiec.laws import FiniteLawUnsupported, _shape
from quivers.qiec.module import QiecModule, installed_handlers
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.terms import (
    Bind,
    Computation,
    Handle,
    If,
    LiteralValue,
    Perform,
    PrimitiveApplication,
    Projection,
    Resume,
    Return,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import REAL, TypeExpr


_REAL_PRIMITIVES = frozenset(
    PRIMITIVES[name].id for name in ("add_real", "sub_real", "mul_real", "gt_real")
)


def _immutable_type(type_: TypeExpr) -> None:
    """Require a Boolean, unit, scalar Real or finite product carrier.

    Parameters
    ----------
    type_ : TypeExpr
        The checked value type at an interval boundary.

    Raises
    ------
    KernelError
        If the type is outside the admitted immutable fragment.
    """
    if type_ == REAL:
        return
    try:
        _shape(type_)
    except FiniteLawUnsupported as error:
        raise KernelError(
            f"resumption interval needs immutable finite values or scalar Real: {error}",
            "qiec-resumption",
        ) from error


def _transparent(body: Computation | Value, *, allow_resume: bool = False) -> None:
    """Check that a region cannot intercept, clone or escape a clause token.

    Parameters
    ----------
    body : Computation or Value
        The checked interval clause, suffix or request operand.
    allow_resume : bool
        Permit direct lexical resume in the operation clause.

    Raises
    ------
    KernelError
        If the region uses opaque values or unproved control.
    """
    pending: list[Computation | Value] = [body]
    while pending:
        node = pending.pop()
        if isinstance(node, LiteralValue):
            _immutable_type(node.type)
            if (
                node.type == REAL
                and isinstance(node.value, float)
                and not isfinite(node.value)
            ):
                raise KernelError(
                    "resumption interval needs finite Real literals",
                    "qiec-resumption",
                )
        elif isinstance(node, Var):
            _immutable_type(node.local.type)
        elif isinstance(node, TupleValue):
            _immutable_type(node.result_type)
            pending.extend(node.items)
        elif isinstance(node, Projection):
            _immutable_type(node.result_type)
            pending.append(node.value)
        elif (
            isinstance(node, PrimitiveApplication)
            and node.primitive in _REAL_PRIMITIVES
        ):
            _immutable_type(node.result_type)
            pending.extend(node.arguments)
        elif isinstance(node, Return):
            pending.append(node.value)
        elif isinstance(node, Bind):
            _immutable_type(node.binder.type)
            pending.extend((node.first, node.then))
        elif isinstance(node, If):
            pending.extend((node.condition, node.then, node.otherwise))
        elif isinstance(node, Resume) and allow_resume and not node.arguments:
            pending.append(node.value)
        else:
            raise KernelError(
                f"resumption interval needs transparent control, found {type(node).__name__}",
                "qiec-resumption",
            )


def _check_interval_installations(module: QiecModule) -> None:
    """Verify every interval handler and its exact single-request installations.

    Parameters
    ----------
    module : QiecModule
        The ordinary type-checked module.

    Raises
    ------
    KernelError
        If a bounded token can share, borrow through another delimiter, or
        execute another request before its normal clause completion.
    """
    handlers = {
        handler.id: handler
        for handler in module.handlers
        if _has_resumption_interval(handler)
    }
    if not handlers:
        return
    effects = {effect.ref.id: effect for effect in module.effects}
    instances = {instance.entry.instance for instance in module.instances}
    for handler in handlers.values():
        effect = effects[handler.effect.id]
        if (
            handler.implementation != "authored"
            or not handler.total
            or handler.forwards_unknown
            or handler.telescope
            or handler.effect.arguments
            or handler.parameters
            or handler.introduced != EMPTY_ROW
            or handler.return_clause is not None
            or handler.input_type != handler.output_type
            or len(effect.operations) != 1
            or effect.operations[0].telescope
            or len(handler.clauses) != 1
            or handler.clauses[0].body is None
        ):
            raise KernelError(
                "resumption interval needs a closed authored single-operation handler with identity return",
                "qiec-resumption",
            )
        operation = effect.operations[0]
        clause = handler.clauses[0]
        assert clause.body is not None
        for type_ in (
            handler.input_type,
            operation.result_type,
            *(item.type for item in operation.arguments),
        ):
            _immutable_type(type_)
        _transparent(clause.body, allow_resume=True)

    for handler in module.handlers:
        bodies = [clause.body for clause in handler.clauses if clause.body is not None]
        if handler.return_clause is not None:
            bodies.append(handler.return_clause.body)
        if any(handlers.keys() & installed_handlers(body) for body in bodies):
            raise KernelError(
                "resumption interval cannot be installed inside a handler clause",
                "qiec-resumption",
            )
    for computation in module.computations:
        body = computation.body
        if not handlers.keys() & installed_handlers(body):
            continue
        if (
            computation.telescope
            or computation.type.effects != EMPTY_ROW
            or not isinstance(body, Handle)
            or body.handler not in handlers
            or body.instance not in instances
            or body.arguments
            or body.static_arguments
            or not isinstance(body.computation, Bind)
            or not isinstance(body.computation.first, Perform)
        ):
            raise KernelError(
                "resumption interval needs an isolated named installation with one request",
                "qiec-resumption",
            )
        request = body.computation.first.request
        handler = handlers[body.handler]
        if (
            request.instance != body.instance
            or request.operation != handler.clauses[0].operation
            or request.static_arguments
        ):
            raise KernelError(
                "resumption interval request must match its installed nominal operation",
                "qiec-resumption",
            )
        for parameter in computation.parameters:
            _immutable_type(parameter.type)
        for operand in request.arguments:
            _transparent(operand)
        _transparent(body.computation.then)


__all__: list[str] = []
