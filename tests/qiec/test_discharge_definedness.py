"""The checked discharge retains eagerly reached value-domain checks."""

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    ExecutionFailure,
    Handle,
    Projection,
    QiecModule,
    Return,
    TupleValue,
    discharge_module,
    host_value,
    run_named,
)

_SOURCE = """\
effect Hop
    take : Real -> Real

instance hop : Hop

handler linear for Hop : Real -> Real [coverage=total]
    take(x : Real) resumes 1 =>
        resume(x)

handler stopped for Hop : Real -> Real [coverage=total]
    take(x : Real) resumes 0 =>
        return x

define discarded(x : Real) : Real !{} =
    handle hop with linear in
        let value <- perform hop.take(x)
        let unused = 1.0 / value
        return value

define merged(x : Real) : Real !{} =
    handle hop with linear in
        let value <- perform hop.take(x)
        if sqrt(value) > 0.0 then
            return x
        else
            return x

define unreachable(x : Real) : Real !{} =
    handle hop with stopped in
        let value <- perform hop.take(x)
        let unused = 1.0 / value
        return value

define oversized(x : Real) : Real !{} =
    handle hop with linear in
        let value <- perform hop.take(x)
        let unused = 9223372036854775808
        return value

handler ordered for Hop : Real -> Real with (state : Real) [coverage=total]
    return value =>
        return value + state
    take(x : Real) resumes 1 =>
        resume(1.0 / x) with (sqrt(x - 1.0))

define resumed(x : Real) : Real !{} =
    handle hop with ordered(0.0) in
        let y <- perform hop.take(x)
        return y

define projected(x : Real) : Real !{} =
    handle hop with linear in
        let value <- perform hop.take(x)
        let pair = (sqrt(value), value)
        return pair[1]
"""


@pytest.fixture(scope="module")
def module():
    compiled = Compiler(parse(_SOURCE)).qiec_module
    assert isinstance(compiled, QiecModule)
    owner = next(item for item in compiled.computations if item.name == "projected")
    handle = owner.body
    assert isinstance(handle, Handle) and isinstance(handle.computation, Bind)
    request = handle.computation
    pair = request.then
    assert isinstance(pair, Bind) and isinstance(pair.first, Return)
    assert isinstance(pair.first.value, TupleValue) and isinstance(pair.then, Return)
    assert isinstance(pair.then.value, Projection)
    result = pair.then.with_(value=pair.then.value.with_(value=pair.first.value))
    projected = owner.with_(body=handle.with_(computation=request.with_(then=result)))
    return compiled.with_(
        computations=tuple(
            projected if item.id == projected.id else item
            for item in compiled.computations
        )
    )


@pytest.mark.parametrize(
    ("entry", "invalid", "message"),
    (
        ("discarded", 0.0, "divides by zero"),
        ("merged", -1.0, "sqrt is applied outside its domain"),
        ("projected", -1.0, "sqrt is applied outside its domain"),
    ),
)
def test_eager_partial_value_survives_discharge(module, entry, invalid, message):
    compiled = discharge_module(module)
    assert compiled.obstacle(entry) is None
    owner = next(item for item in module.computations if item.name == entry)
    assert any(row.computation == owner.id for row in compiled.rewrites)
    for graph in (module, compiled.module):
        assert host_value(run_named(graph, entry, (4.0,)).value) == 4.0
        with pytest.raises(ExecutionFailure, match=message):
            run_named(graph, entry, (invalid,))


def test_grade_zero_still_discards_the_unreached_partial_value(module):
    discharged = discharge_module(module)
    assert discharged.obstacle("unreachable") is None
    for graph in (module, discharged.module):
        assert host_value(run_named(graph, "unreachable", (0.0,)).value) == 0.0


def test_discharge_keeps_unrepresentable_int_literal_failure(module):
    selected = discharge_module(module)
    assert selected.obstacle("oversized") is None
    for graph in (module, selected.module):
        with pytest.raises((ExecutionFailure, ValueError), match="Overflow"):
            run_named(graph, "oversized", (0.0,))


def test_resumption_checks_reply_before_carried_state(module):
    selected = discharge_module(module)
    assert selected.obstacle("resumed") is None
    for graph in (module, selected.module):
        assert host_value(run_named(graph, "resumed", (2.0,)).value) == 1.5
        with pytest.raises(ExecutionFailure, match="divides by zero"):
            run_named(graph, "resumed", (0.0,))
        with pytest.raises(
            ExecutionFailure, match="sqrt is applied outside its domain"
        ):
            run_named(graph, "resumed", (0.5,))
