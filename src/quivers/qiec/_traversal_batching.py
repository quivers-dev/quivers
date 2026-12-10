"""One batched relation request for a traversal of relation queries.

A traversal whose body calls a generated relation query member
(``R.weight``, ``R.log_prob``, ``R.entropy``, ``R.expected_counts``,
``R.expected_arc_counts``) on each item, with weights and limits that do
not depend on the item, is evaluated by the reference machine as one
batched request to the relation engine (``evaluate_batch`` of the query's
runtime), so its path sums are one engine call and one autograd node.
Every other traversal, and every traversal when the engine is switched
off, runs its body at each index as before; the answers are the same
either way.

The checked term is not changed: the reference machine recognizes the
shape of the body when it reaches the traversal, so module hashes and
every target are unaffected.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch

from quivers._lazy import lazy_module
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeHandler, RuntimeRecord
from quivers.qiec.foreign import TextRelationQuery
from quivers.qiec.terms import (
    Bind,
    Call,
    Handle,
    Perform,
    Return,
    TupleValue,
    Traverse,
)
from quivers.qiec.types import RecordType, TypeExpr

if TYPE_CHECKING:
    from quivers.core.relations import switches
    from quivers.qiec import _text_relation
else:
    # the relation engine, and with it NumPy, loads only when a traversal
    # runs: its switches when one is reached, and the runtime of relation
    # queries when a batch runs
    switches = lazy_module("quivers.core.relations.switches")
    _text_relation = lazy_module("quivers.qiec._text_relation")

BATCHED_MEMBERS = frozenset(
    {"weight", "log_prob", "expected_counts", "expected_arc_counts", "entropy"}
)
"""The members a traversal sends to the engine as one batched request."""


_BATCHING: ContextVar[bool] = ContextVar("traversal_batching", default=True)


@contextmanager
def traversal_batching(enabled: bool) -> Iterator[None]:
    """Turn the batching of traversals on or off within a block.

    The answers are the same either way; the switch is for comparing the
    two evaluations.

    Parameters
    ----------
    enabled : bool
        Whether a traversal of relation queries is one batched request.

    Yields
    ------
    None
        Inside the block.
    """
    token = _BATCHING.set(enabled)
    try:
        yield
    finally:
        _BATCHING.reset(token)


def _shared(first: object, other: object) -> bool:
    """Whether two runtime values are the same weights or limits.

    Records, tuples, and constructors compare part by part, a tensor by
    identity (the same live parameter), and anything else by equality.

    Parameters
    ----------
    first, other : object
        The runtime values of two items.

    Returns
    -------
    bool
        Whether the items share the value.
    """
    if first is other:
        return True
    if isinstance(first, RuntimeRecord):
        return (
            isinstance(other, RuntimeRecord)
            and first.labels == other.labels
            and all(map(_shared, first.values, other.values))
        )
    if isinstance(first, tuple):
        return (
            isinstance(other, tuple)
            and len(first) == len(other)
            and all(map(_shared, first, other))
        )
    if isinstance(first, RuntimeConstructor):
        return (
            isinstance(other, RuntimeConstructor)
            and first.constructor == other.constructor
            and first.static_arguments == other.static_arguments
            and len(first.fields) == len(other.fields)
            and all(map(_shared, first.fields, other.fields))
        )
    if isinstance(first, torch.Tensor) or isinstance(other, torch.Tensor):
        return False
    return type(first) is type(other) and first == other


def batched_traversal(
    traversal: Traverse,
    extent: int,
    computations: Mapping[object, object],
    instantiate: Callable[
        [object, tuple[object, ...]], tuple[tuple[object, ...], object]
    ],
    handler_for: Callable[[object], RuntimeHandler],
    value_at: Callable[[object, Mapping[object, object]], object],
    run: Callable[[object, Mapping[object, object]], object],
    environment: Mapping[object, object],
    index: Callable[[int], object],
) -> object | None:
    """The traversal's answers from one batched request, when it has that shape.

    Parameters
    ----------
    traversal : Traverse
        The traversal.
    extent : int
        Its extent, at least one.
    computations : Mapping
        The module's computations by identifier.
    instantiate : Callable
        The evaluator's instantiation of a computation at static arguments,
        giving its parameters and body.
    handler_for : Callable
        The evaluator's attached handler of a handler identifier.
    value_at : Callable
        The evaluator's evaluation of a value in an environment.
    run : Callable
        The evaluator's run of a pure computation in an environment, for
        the slots of a relation whose weights are indexed or constant.
    environment : Mapping
        The bindings in scope for the body, without the index.
    index : Callable
        The runtime value of an index.

    Returns
    -------
    object or None
        The traversal's value (a tensor over the items, or the items'
        counts records), or ``None`` when the body is not one batchable
        relation query, the engine is switched off, or the items do not
        share their weights and limits: the traversal then runs as a loop.
    """
    body = traversal.body
    if not isinstance(body, Call):
        return None
    callee = computations.get(body.callee)
    if callee is None:
        return None
    parameters, member = instantiate(callee, body.static_arguments)
    slots = None
    helper: object = None
    if isinstance(member, Bind) and isinstance(member.first, Call):
        # a relation with indexed or constant weights reads its slots from
        # the weights record first
        slots, helper, member = member.binder, member.first, member.then
    after = None
    if (
        isinstance(member, Bind)
        and isinstance(member.first, Handle)
        and isinstance(member.then, Return)
    ):
        # the counts of the slots are rebuilt as the user's counts
        after, member = member, member.first
    if not isinstance(member, Handle) or not isinstance(member.computation, Perform):
        return None
    request = member.computation.request
    if len(request.arguments) != 1 or not isinstance(request.arguments[0], TupleValue):
        return None
    if not (switches.current_options().enabled and _BATCHING.get()):
        return None
    runtime = handler_for(member.handler)
    definition = runtime.definition
    adapter = definition.foreign
    if (
        not isinstance(adapter, TextRelationQuery)
        or adapter.operation not in BATCHED_MEMBERS
        or adapter.tape is not None
    ):
        return None
    single: TypeExpr = definition.output_type
    if adapter.operation == "expected_counts" and not isinstance(single, RecordType):
        return None
    items = request.arguments[0].items
    tapes = len(adapter.words)
    if len(items) != tapes + 2 or len(parameters) != tapes + 2:
        return None
    weights: object = None
    limits: object = None
    observations: list[tuple[object, ...]] = []
    scopes: list[dict[object, object]] = []
    first: tuple[object, ...] = ()
    shared_scope: dict[object, object] = {}
    for position in range(extent):
        scope = dict(environment)
        scope[traversal.binder] = index(position)
        arguments = tuple(value_at(argument, scope) for argument in body.arguments)
        if position == 0:
            first = arguments[tapes:]
            shared_scope = dict(zip(parameters[tapes:], first, strict=True))
            if slots is not None:
                shared_scope[slots] = run(helper, shared_scope)
        elif not all(
            _shared(a, b) for a, b in zip(first, arguments[tapes:], strict=True)
        ):
            return None
        member_scope = {
            **shared_scope,
            **dict(zip(parameters[:tapes], arguments[:tapes], strict=True)),
        }
        scopes.append(member_scope)
        if position == 0:
            # every item shares its weights and limits, so the request's
            # records are read once
            weights = value_at(items[tapes], member_scope)
            limits = value_at(items[tapes + 1], member_scope)
        observations.append(
            tuple(value_at(item, member_scope) for item in items[:tapes])
        )
    name = definition.name.split(".", 1)[0]
    query = _text_relation._query_for(adapter, name)
    answers = query.evaluate_batch(
        (tuple(observations), weights, limits),
        single if isinstance(single, RecordType) else traversal.result_type,
    )
    each: list[object]
    if adapter.operation == "expected_counts":
        # a tensor of counts records is held as one record per item
        if not isinstance(answers, RuntimeRecord):
            raise TypeError("a batch of expected counts answers with a record")
        each = []
        for position in range(extent):
            values: list[object] = []
            for field in answers.values:
                if not isinstance(field, torch.Tensor):
                    raise TypeError("a batch of expected counts holds tensors")
                values.append(field[position])
            each.append(RuntimeRecord(labels=answers.labels, values=tuple(values)))
    elif after is None:
        return answers
    elif isinstance(answers, torch.Tensor):
        each = list(answers.unbind(0))
    else:
        raise TypeError("a batch of scalar queries answers with a tensor")
    if after is not None:
        each = [
            value_at(after.then.value, {**scope, after.binder: answer})
            for scope, answer in zip(scopes, each, strict=True)
        ]
        if adapter.operation != "expected_counts":
            scalars: list[torch.Tensor] = []
            for answer in each:
                if not isinstance(answer, torch.Tensor):
                    raise TypeError("a scalar query's rebuilt answer is a tensor")
                scalars.append(answer)
            return torch.stack(scalars)
    return tuple(each)


__all__ = ["BATCHED_MEMBERS", "batched_traversal", "traversal_batching"]
