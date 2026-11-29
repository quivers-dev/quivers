"""Check default companion lowering on acyclic stateful call graphs."""

from fractions import Fraction

import pytest
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    Call,
    EffectScalarObservationRequest,
    ExactJvp,
    Handle,
    Perform,
    Return,
    RuntimeConfiguration,
    RuntimeSelection,
    classify_handler_carrier,
    discharge_computation,
    dumps,
    exact_jvp,
    loads,
    run_named,
)
from quivers.qiec import discharge
from quivers.qiec.builtins import SCORE_ADD
from quivers.qiec.identifiers import SourceOrigin
from quivers.transpile import transpile
from quivers.transpile import _pure_calls
from quivers.transpile._api import UnsupportedConstruct

_STATE = """\
effect Cell
    read : Real -> Real

instance cell : Cell

handler thread for Cell : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value + s
    read(u : Real) resumes 1 =>
        resume(s) with (s + 1.0)

define helper0() : Real !{cell} =
    perform cell.read(0.0)
"""

_OBSERVE = """
instance score : Score

handler accumulate for Score : Real -> (Real * LogWeight) [coverage=total, implementation=foreign]
    add resumes 1

define mark(v : Real) : Real !{score} =
    perform score.add(weight(2.0 * v))
    return v

define observe(s : Real) : Real * LogWeight !{} =
    handle score with accumulate in
        let value <- subject(s)
        mark(value)
"""

_PROGRAM = """
object UnitInput : FinSet 1
object Output : Real 1

program measured(s : Real) : UnitInput -> Output
    let mean <- subject(s)
    let output <- sample Normal(loc=mean, scale=1.0)
    return output

export measured
"""

_POINT = Fraction(3, 2)
_DIRECTION = Fraction(2)


def _source(depth, *, shared=True, grade="1", abort=False):
    header = _STATE.replace("resumes 1", f"resumes {grade}")
    if abort:
        header = header.replace(
            "    read : Real -> Real", "    read : Real -> Real\n    end : Real -> Real"
        ).replace(
            "define helper0() : Real !{cell} =\n    perform cell.read(0.0)",
            """    end(u : Real) resumes 0 =>
        return u + 10.0 * s

define helper0() : Real !{cell} =
    let reply <- perform cell.read(0.0)
    if reply > 2.0 then
        perform cell.end(reply)
    else
        return reply""",
        )
    calls = "".join(
        f"""
define helper{i}() : Real !{{cell}} =
    let first <- helper{i - 1}()
"""
        + (
            f"    let second <- helper{i - 1}()\n    return first + second\n"
            if shared
            else "    return first + 1.0\n"
        )
        for i in range(1, depth + 1)
    )
    return (
        header
        + calls
        + f"""
define subject(s : Real) : Real !{{}} =
    handle cell with thread(s) in
        helper{depth}()
"""
    )


def _terms(body):
    yield body
    if isinstance(body, Bind):
        yield from _terms(body.first)
        yield from _terms(body.then)
    elif isinstance(body, Handle):
        yield from _terms(body.computation)
    else:
        assert isinstance(body, Call | Perform | Return)


def _entry(module, name):
    return next(item for item in module.computations if item.name == name)


def _expected(reads):
    # Read i returns s+i, and the boundary contributes the final state s+reads.
    return ExactJvp(
        (reads + 1) * _POINT + reads * (reads + 1) // 2, (reads + 1) * _DIRECTION
    )


def _compile(source):
    return Compiler(parse(source), module_name="repeated-state-calls")


@pytest.mark.parametrize("depth", (1, 4, 8, 10))
def test_shared_state_calls_lower_before_expansion_and_keep_the_dynamic_calls(
    depth, monkeypatch
):
    compiler = _compile(_source(depth))
    source = compiler.qiec_module
    assert source is not None
    owner = _entry(source, "subject")
    assert classify_handler_carrier(source, source.handlers[0].id).kind == "tail-state"

    ordinary = discharge._discharged

    def disallow_expansion(computation, tables):
        assert computation.id != owner.id, "expanded a shared state call graph"
        return ordinary(computation, tables)

    monkeypatch.setattr(discharge, "_discharged", disallow_expansion)
    plan = compiler.effect_plan("subject")
    assert plan.bundle.module == source
    assert plan.discharge.obstacles == ()
    (rewrite,) = plan.discharge.rewrites
    assert (rewrite.computation, rewrite.method) == (owner.id, "recursive-state")
    assert plan.stages[0].rewrite == rewrite
    assert len(rewrite.companions) == len(set(rewrite.companions)) == depth + 1

    compiled = plan.discharge.module
    staged = {item.id: item for item in compiled.computations}
    retained = (owner.id, *rewrite.companions)
    declared = {item.id for item in source.computations}
    assert set(staged) - declared == set(rewrite.companions)
    assert (
        sum(len(tuple(_terms(staged[key].body))) for key in retained) == 9 * depth + 14
    )
    origins: list[SourceOrigin] = []
    for parent, next_ in zip(retained[:-1], retained[1:], strict=True):
        calls = [term for term in _terms(staged[parent].body) if isinstance(term, Call)]
        assert tuple(term.callee for term in calls) == (next_,) * (
            1 if parent == owner.id else 2
        )
        origins.extend(term.origin for term in calls)
    assert len(set(origins)) == 2 * depth + 1
    assert set(origins) == {
        term.origin
        for definition in source.computations
        for term in _terms(definition.body)
        if isinstance(term, Call)
    }

    expected = _expected(2**depth)
    roundtrip = loads(dumps(compiled))
    for graph in (source, compiled, roundtrip):
        assert exact_jvp(graph, "subject", (_POINT,), (_DIRECTION,)) == expected
    compared = plan.check_native_observation(
        EffectScalarObservationRequest((_POINT,), (_DIRECTION,))
    )
    assert compared.comparison.source == compared.comparison.staged == expected
    assert compared.comparison.status == "checked"
    for graph in (source, compiled):
        result = run_named(graph, "subject", (float(_POINT),))
        assert result.value.item() == float(expected.value)
        assert sum(event.event == "call.entered" for event in result.trace) == (
            2 ** (depth + 1) - 1
        )


def test_outward_address_survives_the_selected_companion_stage():
    compiler = _compile(_source(3) + _OBSERVE)
    source = compiler.qiec_module
    assert source is not None
    owner = _entry(source, "subject")
    plan = compiler.effect_plan("subject")
    (rewrite,) = plan.discharge.rewrites
    assert rewrite.computation == owner.id
    receipt = plan.target_evidence("pyro")
    selected = next(item for item in receipt.stages if item.computation == owner.id)
    assert selected.stage == "source-handler" and selected.companions == ()
    assert plan.verify_target_evidence(loads(dumps(receipt))) == receipt
    stan = plan.target_evidence("stan")
    assert "qiec:capability:tuple:subject" in stan.refusals

    runtime = RuntimeConfiguration(
        selections=(
            RuntimeSelection(
                provider="core", options={"handlers": {"accumulate": {"kind": "score"}}}
            ),
        ),
    )
    expected = _expected(8)
    observations = []
    for graph in (source, plan.discharge.module):
        run = run_named(graph, "observe", (float(_POINT),), runtime=runtime)
        assert run.value[0].item() == float(expected.value)
        assert run.value[1].item() == float(2 * expected.value)
        outward = tuple(
            event.detail["address"]
            for event in run.trace
            if event.event == "operation.requested"
            and event.detail["operation"] == str(SCORE_ADD)
        )
        (address,) = outward
        assert address[1] == (("call", "mark#17"),)
        assert address[2] == ()
        observations.append(address)
        local_requests = [
            event
            for event in run.trace
            if event.event == "operation.requested"
            and event.detail["operation"] != str(SCORE_ADD)
        ]
        assert len(local_requests) == (8 if graph is source else 0)
    assert observations[0] == observations[1]


def test_abort_short_circuits_a_shared_call_graph_in_native_and_pyro():
    source_text = _source(6, abort=True)
    compiler = _compile(source_text)
    source = compiler.qiec_module
    assert source is not None
    plan = compiler.effect_plan("subject")
    assert (
        classify_handler_carrier(source, source.handlers[0].id).kind == "tail-or-abort"
    )
    (rewrite,) = plan.discharge.rewrites
    assert rewrite.method == "recursive-state" and len(rewrite.companions) == 7
    # The second read returns s+1 after advancing the state to s+2.
    expected = ExactJvp(11 * _POINT + 21, 11 * _DIRECTION)
    actual = plan.check_jvp((_POINT,), (_DIRECTION,))
    assert actual.source == actual.staged == expected
    assert actual.status == "checked"
    receipt = plan.target_evidence("pyro")
    assert receipt.projection == "discharged" and receipt.refusals == ()
    selected = next(
        item for item in receipt.stages if item.computation == plan.computation
    )
    assert (
        selected.stage == "recursive-state"
        and selected.companions == rewrite.companions
    )
    assert plan.verify_target_evidence(loads(dumps(receipt))) == receipt
    namespace = {}
    exec(transpile(parse(source_text), target="pyro"), namespace)
    assert namespace["qiec_subject"](float(_POINT)) == float(expected.value)


def test_single_use_and_unsupported_grade_keep_ordinary_stage_decisions():
    single = _compile(_source(4, shared=False)).effect_plan("subject")
    (rewrite,) = single.discharge.rewrites
    assert rewrite.method == "handler-discharge" and rewrite.companions == ()
    original = _entry(single.bundle.module, "subject")
    assert _entry(single.discharge.module, "subject") == discharge_computation(
        original, single.bundle.module
    )
    assert single.check_jvp((_POINT,), (_DIRECTION,)).staged == ExactJvp(
        2 * _POINT + 5, 4
    )

    unchecked = _compile(_source(10, grade="omega")).effect_plan("subject")
    (obstacle,) = unchecked.discharge.obstacles
    assert obstacle.kind == "growth"
    assert unchecked.discharge.rewrites == ()
    assert (
        next(
            stage.stage
            for stage in unchecked.stages
            if stage.computation == unchecked.computation
        )
        == "reference"
    )
    assert unchecked.check_jvp((_POINT,), (_DIRECTION,)).source == _expected(2**10)


def test_inline_target_checks_ordinary_budget_before_unfolding_companions(monkeypatch):
    ordinary = _pure_calls._discharged
    lookup = _pure_calls.inline_call
    attempts = []

    def bounded(owner, tables):
        result = ordinary(owner, tables)
        attempts.append(result)
        return result

    def reject_companion_expansion(owner, *args, **kwargs):
        assert not owner.name.startswith("__state_")
        return lookup(owner, *args, **kwargs)

    monkeypatch.setattr(_pure_calls, "_discharged", bounded)
    monkeypatch.setattr(_pure_calls, "inline_call", reject_companion_expansion)

    small = parse(_source(3) + _PROGRAM)
    artifact = transpile(small, target="stan")
    assert b"target +=normal_lpdf(output | mean,1);" in artifact
    small_plan = Compiler(small).effect_plan("measured")
    assert small_plan.target_evidence("stan").projection == "program-plan"
    assert attempts and all(result.name == "subject" for result in attempts)

    attempts.clear()
    large = parse(_source(10) + _PROGRAM)
    with pytest.raises(UnsupportedConstruct) as refused:
        transpile(large, target="stan")
    assert "qiec:capability:tuple:subject" in refused.value.kinds
    large_plan = Compiler(large).effect_plan("measured")
    report = large_plan.target_evidence("stan")
    assert report.refusals == tuple(refused.value.kinds)
    assert attempts and all(attempt.kind == "growth" for attempt in attempts)
