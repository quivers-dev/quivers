"""A static scope preserves explicitly declared residual nominal effects."""

from dataclasses import replace
from fractions import Fraction

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EMPTY_ROW,
    REAL,
    Bind,
    CheckContext,
    Handle,
    KernelError,
    Local,
    Perform,
    RowVariable,
    RowVariableId,
    ScopedHandlerElaboration,
    ScopedOperation,
    Var,
    discharge_module,
    dumps,
    elaborate_static_scope,
    exact_jvp,
    loads,
    run_named,
)


_SOURCE = """\
effect Reader
    read_value : Unit -> Real

instance reader : Reader
instance other : Reader

handler fixed for Reader : Real -> Real with (value : Real) [coverage=total, forwards=none, implementation=authored]
    read_value resumes 1 =>
        resume(value)

define mixed(captured : Real) : Real !{reader, other} =
    let a <- perform reader.read_value()
    let b <- perform other.read_value()
    return 3.0 * a + 5.0 * b + captured

define layer(inner : Real, captured : Real) : Real !{other} =
    handle reader with fixed(inner) in
        mixed(captured)

define demo(outer : Real, inner : Real, kept : Real, captured : Real) : Real !{} =
    handle other with fixed(kept) in
        handle reader with fixed(outer) in
            let before <- perform reader.read_value()
            let during <- layer(inner, captured)
            let after <- perform reader.read_value()
            return before * 100.0 + during * 10.0 + after
"""

_POINT = (2, 5, 11, 7)
_DIRECTION = (1, 3, -2, 4)


@pytest.fixture
def setup():
    module = Compiler(parse(_SOURCE), module_name="static-residual-reader").qiec_module
    assert module is not None
    definitions = {item.name: item for item in module.computations}
    layer, mixed = definitions["layer"], definitions["mixed"]
    assert isinstance(layer.body, Handle)
    inner, capture = layer.parameters
    context = CheckContext().extend(inner).extend(capture)
    operation = ScopedOperation("local", mixed.type, layer.type, (REAL,))
    elaboration = ScopedHandlerElaboration(layer.body.instance, layer.body.handler)
    return module, definitions, operation, elaboration, capture, context


def _elaborate(setup, *, operation=None, elaboration=None):
    module, definitions, declared, selected, capture, context = setup
    return elaborate_static_scope(
        module,
        declared if operation is None else operation,
        selected if elaboration is None else elaboration,
        definitions["mixed"].body,
        (Var(local=definitions["layer"].parameters[0]),),
        captures=(capture,),
        context=context,
    )


def _replace_layer(module, layer):
    return module.with_(
        computations=tuple(
            layer if item.id == layer.id else item for item in module.computations
        )
    )


def _observe(module):
    run = run_named(module, "demo", _POINT)
    requests = tuple(
        (event.detail["instance"], event.detail["address"])
        for event in run.trace
        if event.event == "operation.requested"
    )
    return float(run.value), requests


def test_static_reader_keeps_its_other_instance_and_original_requests(setup):
    module, definitions, _, chosen, _, _ = setup
    layer, mixed, demo = (definitions[name] for name in ("layer", "mixed", "demo"))
    other = next(
        item.entry.instance for item in module.instances if item.name == "other"
    )
    term = _elaborate(setup)
    assert term.computation is mixed.body
    assert layer.type.effects.contains(other) and not layer.type.effects.contains(
        chosen.instance
    )
    candidate = _replace_layer(module, layer.with_(body=term))
    wire = dumps(candidate)
    restored = loads(wire)
    assert dumps(restored) == wire and "ScopedOperation" not in wire
    observed, trace = _observe(restored)
    assert _observe(candidate) == (observed, trace)
    assert observed == 101 * 2 + 30 * 5 + 50 * 11 + 10 * 7
    assert _observe(module)[0] == observed
    assert [instance for instance, _ in trace] == [
        str(chosen.instance),
        str(chosen.instance),
        str(other),
        str(chosen.instance),
    ]
    assert isinstance(mixed.body, Bind) and isinstance(mixed.body.then, Bind)
    a, b = mixed.body.first, mixed.body.then.first
    assert isinstance(a, Perform) and isinstance(b, Perform)
    assert trace[1][1][0] == str(a.request.origin.static_site)
    assert trace[2][1][0] == str(b.request.origin.static_site)
    assert len({address for _, address in trace}) == 4

    discharged = discharge_module(restored)
    assert discharged.obstacle("layer") is None
    target_layer = next(
        item for item in discharged.module.computations if item.id == layer.id
    )
    assert target_layer.type == layer.type
    assert target_layer.body != term
    partially_lowered = _replace_layer(restored, target_layer)
    assert _observe(partially_lowered) == (observed, (trace[0], trace[2], trace[3]))
    assert demo.type.effects == EMPTY_ROW
    for actual in (restored, partially_lowered):
        result = exact_jvp(actual, "demo", _POINT, _DIRECTION)
        derivative = 101 * 1 + 30 * 3 + 50 * (-2) + 10 * 4
        assert (result.value, result.tangent) == (
            Fraction(observed),
            Fraction(derivative),
        )

    # A second residual read keeps this constant handler's result and changes its trace.
    assert isinstance(term.computation, Bind) and isinstance(
        term.computation.then, Bind
    )
    copied = Bind(
        first=term.computation.then.first,
        binder=Local(name="discarded", type=REAL),
        then=term.computation.then,
    )
    duplicated = term.with_(computation=term.computation.with_(then=copied))
    assert _observe(_replace_layer(module, layer.with_(body=duplicated))) == (
        observed,
        (trace[0], trace[1], trace[2], trace[2], trace[3]),
    )


def test_closed_residual_row_pins_the_selected_instance(setup):
    module, definitions, operation, selected, _, _ = setup
    other = next(
        item.entry.instance for item in module.instances if item.name == "other"
    )
    with pytest.raises(KernelError, match="closed result row"):
        _elaborate(
            setup,
            operation=replace(
                operation, result_type=operation.result_type.with_(effects=EMPTY_ROW)
            ),
        )
    with pytest.raises(KernelError, match="closed result row"):
        _elaborate(setup, elaboration=replace(selected, instance=other))
    with pytest.raises(KernelError, match="declared named instance"):
        _elaborate(
            setup, operation=replace(operation, body_type=definitions["layer"].type)
        )

    body_row = operation.body_type.effects
    open_body = operation.body_type.with_(
        effects=body_row.with_(
            tail=RowVariable(
                name="ambient",
                identity=RowVariableId.derive("scoped-reader", "ambient"),
                lacks=tuple(entry.instance for entry in body_row.entries),
            )
        )
    )
    with pytest.raises(KernelError, match="closed body row"):
        _elaborate(setup, operation=replace(operation, body_type=open_body))
