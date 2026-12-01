"""Generic code cannot handle an instance it was not given.

``generic`` installs a handler for ``robust`` around its own request and
around an application of a function ``f`` whose row is an open variable.
A caller that instantiates the variable with ``robust`` must see its own
request answered by its own handler: the request tunnels past the generic
handler. The kernel rejects a body in which the generic handler could
intercept such a request, and the elaborator inserts the masks that route
it. Without the masks the generic handler halves the caller's request.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import (
    Bind,
    Call,
    Handle,
    KernelError,
    Local,
    Mask,
    NamedComputation,
    Perform,
    QiecModule,
    discharge_module,
    infer_computation,
    run_named,
    validate_module,
)
from quivers.qiec.checking import CheckContext
from quivers.qiec.evidence_passing import continuation_captures
from quivers.qiec.module import _children
from quivers.qiec.serialization import dumps, loads

_HANDLERS = """
effect Robust
    shrink : Real -> Real

instance robust : Robust

handler half_weight for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes 1 =>
        resume(0.5 * x)

handler tenth for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes 1 =>
        resume(0.1 * x)

handler doubled for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes omega =>
        let a <- resume(x)
        let b <- resume(2.0 * x)
        return a + b

define caller_fn(x : Real) : Real !{robust} =
    let y <- perform robust.shrink(x)
    return y

define pure_fn(x : Real) : Real !{} =
    return x
"""

_GENERIC = (
    _HANDLERS
    + """
define generic(f : Real -> Real !{| rho}) : Real !{| rho} =
    handle robust with half_weight in
        let own <- perform robust.shrink(8.0)
        let theirs <- f(10.0)
        return own + theirs

define inner_generic(f : Real -> Real !{| rho}) : Real !{| rho} =
    handle robust with half_weight in
        let own <- perform robust.shrink(8.0)
        let theirs <- f(10.0)
        return own + theirs

define twice_nested(f : Real -> Real !{| rho}) : Real !{| rho} =
    handle robust with half_weight in
        let outer_own <- perform robust.shrink(4.0)
        let inner <- inner_generic(f)
        return outer_own + inner

define multishot_direct() : Real !{} =
    handle robust with doubled in
        let theirs <- caller_fn(10.0)
        let own <- perform robust.shrink(1.0)
        return own + theirs

define caller() : Real !{} =
    handle robust with tenth in
        generic(caller_fn)

define caller_pure() : Real !{} =
    generic(pure_fn)

define caller_nested() : Real !{} =
    handle robust with tenth in
        twice_nested(caller_fn)

define caller_multishot() : Real !{} =
    handle robust with tenth in
        let base <- perform robust.shrink(100.0)
        let shots <- multishot_direct()
        return base + shots
"""
)


def _module(source: str) -> QiecModule:
    """A source's checked module."""
    compiler = Compiler(parse(source), module_name="tunnel", file_path="t.qvr")
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


def _computation(module: QiecModule, name: str) -> NamedComputation:
    """A module's computation of a name."""
    return next(item for item in module.computations if item.name == name)


def _nodes(root: object) -> list[object]:
    """Every node reachable from a term."""
    found: list[object] = []
    pending = [root]
    while pending:
        item = pending.pop()
        found.append(item)
        pending.extend(_children(item))
    return found


def _unmasked(node: object) -> object:
    """A term with every mask removed, as a generic handler would see it."""
    if isinstance(node, Mask):
        return _unmasked(node.body)
    if isinstance(node, tuple):
        return tuple(_unmasked(item) for item in node)
    if isinstance(node, NamedComputation | Perform) or not hasattr(
        type(node), "__field_specs__"
    ):
        if isinstance(node, NamedComputation):
            return node.with_(body=_unmasked(node.body))
        return node
    changes = {
        name: _unmasked(getattr(node, name)) for name in type(node).__field_specs__
    }
    return node.with_(**changes)


@pytest.fixture(scope="module")
def generic() -> QiecModule:
    """The checked module with the generic computations."""
    return _module(_GENERIC)


def test_the_callers_request_tunnels_past_the_generic_handler(
    generic: QiecModule,
) -> None:
    # The generic handler halves its own request (8 -> 4); the caller's
    # request reaches the caller's handler (10 -> 1), not the generic one,
    # which would give 5.
    assert float(run_named(generic, "caller", ()).value) == pytest.approx(5.0)


def test_the_generic_handler_still_answers_its_own_requests(
    generic: QiecModule,
) -> None:
    assert float(run_named(generic, "caller_pure", ()).value) == pytest.approx(14.0)


def test_every_generic_handler_is_skipped(generic: QiecModule) -> None:
    # Two generic handlers, one in each generic computation: each answers
    # its own computation's request (4 -> 2, 8 -> 4); the caller's request
    # skips both and reaches `tenth` (10 -> 1).
    assert float(run_named(generic, "caller_nested", ()).value) == pytest.approx(7.0)
    for name in ("inner_generic", "twice_nested"):
        body = _computation(generic, name).body
        assert len([node for node in _nodes(body) if isinstance(node, Mask)]) == 1


def test_a_mask_survives_multishot_resumption(generic: QiecModule) -> None:
    """A mask is a frame of the captured continuation: each shot of a
    multi-shot handler reinstates it, so each shot's tunneled request
    skips the same handler."""
    direct = _computation(generic, "multishot_direct")
    call = next(node for node in _nodes(direct.body) if isinstance(node, Call))
    robust = next(entry.instance for entry in call.effects.entries)

    def masked(node: object) -> object:
        if node is call:
            return Mask(instance=robust, body=call)
        if isinstance(node, Bind | Handle):
            changes = {
                name: masked(getattr(node, name))
                for name in ("first", "then", "computation")
                if hasattr(node, name)
            }
            return node.with_(**changes)
        return node

    row = call.effects
    outer = _computation(generic, "caller_multishot")

    def retyped(node: object) -> object:
        if isinstance(node, Call) and node.callee == direct.id:
            return node.with_(effects=row)
        if isinstance(node, Bind | Handle):
            changes = {
                name: retyped(getattr(node, name))
                for name in ("first", "then", "computation")
                if hasattr(node, name)
            }
            return node.with_(**changes)
        return node

    tunneled = generic.with_(
        computations=tuple(
            item.with_(body=masked(item.body), type=item.type.with_(effects=row))
            if item.id == direct.id
            else item.with_(body=retyped(item.body))
            if item.id == outer.id
            else item
            for item in generic.computations
        )
    )
    validate_module(tunneled)
    # `tenth` answers the caller's own request (100 -> 10) and the tunneled
    # one (10 -> 1); `doubled` resumes its own request twice (1, then 2).
    expected = 10.0 + (1.0 + 1.0) + (2.0 + 1.0)
    assert float(run_named(tunneled, "caller_multishot", ()).value) == pytest.approx(
        expected
    )
    # The mutation control: without the mask `doubled` intercepts it.
    assert float(run_named(generic, "caller_multishot", ()).value) != pytest.approx(
        expected
    )


def test_without_masks_the_generic_handler_would_intercept(
    generic: QiecModule,
) -> None:
    """The mutation control: removing the masks changes the answer, and the
    kernel rejects the unmasked body before it can run."""
    unmasked = generic.with_(
        computations=tuple(
            _unmasked(item) if item.name == "generic" else item
            for item in generic.computations
        )
    )
    with pytest.raises(KernelError, match="mask the instance there") as error:
        validate_module(unmasked)
    assert error.value.code == "qiec-tunnel"
    assert "computation 'generic'" in str(error.value)


def test_a_masked_request_is_typed_past_the_handler_it_skips(
    generic: QiecModule,
) -> None:
    """A masked explicit request survives the handler it skips, so a row
    that forgot the tunnel would be caught: the computation's type keeps
    the request."""
    fn = _computation(generic, "caller_fn")
    own = next(node for node in _nodes(fn.body) if isinstance(node, Perform))
    registry = validate_module(generic)
    context = CheckContext().extend(fn.parameters[0])
    handled = Handle(
        instance=own.request.instance,
        handler=next(h.id for h in generic.handlers if h.name == "half_weight"),
        computation=Bind(
            binder=Local(name="mine", type=own.request.result_type),
            first=own,
            then=Mask(instance=own.request.instance, body=own),
        ),
    )
    inferred = infer_computation(handled, registry, context)
    assert inferred.effects.contains(own.request.instance)
    unmasked = handled.with_(computation=handled.computation.with_(then=own))
    assert not infer_computation(unmasked, registry, context).effects.contains(
        own.request.instance
    )


def test_a_row_stated_to_lack_the_instance_needs_no_mask() -> None:
    module = _module(
        _HANDLERS
        + """
define sealed(f : Real -> Real !{| rho lacks robust}) : Real !{| rho lacks robust} =
    handle robust with half_weight in
        let own <- perform robust.shrink(8.0)
        let theirs <- f(10.0)
        return own + theirs

define sealed_pure() : Real !{} =
    sealed(pure_fn)
"""
    )
    body = _computation(module, "sealed").body
    assert not any(isinstance(node, Mask) for node in _nodes(body))
    assert float(run_named(module, "sealed_pure", ()).value) == pytest.approx(14.0)


def test_a_sealed_generic_refuses_a_function_that_requests_the_instance() -> None:
    with pytest.raises(QiecDiagnosticError) as error:
        _module(
            _HANDLERS
            + """
define sealed(f : Real -> Real !{| rho lacks robust}) : Real !{| rho lacks robust} =
    handle robust with half_weight in
        let theirs <- f(10.0)
        let own <- perform robust.shrink(8.0)
        return own + theirs

define leaky() : Real !{} =
    handle robust with tenth in
        sealed(caller_fn)
"""
        )
    assert "lacks" in str(error.value) or "lack" in str(error.value)


def test_a_call_given_the_instance_and_an_open_row_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError) as error:
        _module(
            _HANDLERS
            + """
define both(f : Real -> Real !{| rho lacks robust}) : Real !{robust | rho lacks robust} =
    let own <- perform robust.shrink(1.0)
    let theirs <- f(1.0)
    return own + theirs

define ambiguous(f : Real -> Real !{| rho}) : Real !{| rho} =
    handle robust with half_weight in
        both(f)
"""
        )
    assert error.value.code in ("qiec-tunnel", "qiec-row", "qiec-call")


def test_masks_serialize_and_evidence_passing_compiles_them(
    generic: QiecModule,
) -> None:
    round_trip = loads(dumps(generic))
    assert isinstance(round_trip, QiecModule)
    assert float(run_named(round_trip, "caller", ()).value) == pytest.approx(5.0)
    discharged = discharge_module(generic)
    # The first-order boundary specializes the generic computations to the
    # functions they are given; the masked requests are then explicit, and
    # evidence passing answers each by the handler the mask routes it to.
    assert discharged.obstacles == ()
    assert not any(
        isinstance(node, Mask)
        for item in discharged.module.computations
        for node in _nodes(item.body)
    )
    assert continuation_captures(discharged.module) == ()
    assert float(run_named(discharged.module, "caller", ()).value) == pytest.approx(5.0)
