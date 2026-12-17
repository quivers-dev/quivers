"""Check the value, trace, and cost of abortable recursive state lowering."""

from fractions import Fraction
from hashlib import sha256
from math import ceil

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EMPTY_ROW,
    REAL,
    Bind,
    Call,
    Case,
    Evaluator,
    ExactGradient,
    ExactJvp,
    Handle,
    JvpBoundaryError,
    LiteralValue,
    NumberDomain,
    StateSpecializationLimit,
    StateSpecializationUnsupported,
    Var,
    classify_handler_carrier,
    discharge_module,
    dumps,
    exact_gradient,
    exact_jvp,
    loads,
    run_named,
    run_program,
    specialize_recursive_state,
    validate_module,
)
from quivers.qiec.builtins import SCORE_ADD
from quivers.qiec.execution import ExecutionFailure
from quivers.transpile import transpile
from quivers.transpile._entry import _emit_target, _prepare_target
from quivers.transpile.qiec_ir import _lower_target_ir, project_for_target
from tests.qiec.test_state_specialization import _terms

_SOURCE = """\
object UnitInput : FinSet 1
object Output : Real 1

effect Cursor
    advance : Real -> Real
    halt : Real -> Real

instance cursor : Cursor
instance score : Score

define prefix(s : Real, v : Real) : Real !{} =
    return s + v

define terminal(s : Real, v : Real) : Real !{} =
    return 3.0 * s + 5.0 * v

define finish(value : Real, s : Real) : Real !{} =
    return 7.0 * value + 11.0 * s

define post(step : Real, rest : Real, scale : Real) : Real !{} =
    return 2.0 * rest + 3.0 * step / scale

handler threaded for Cursor : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        finish(value, s)
    advance(v : Real) resumes 1 =>
        let reply <- prefix(s, v)
        resume(reply) with (s + 2.0 * v)
    halt(v : Real) resumes 0 =>
        terminal(s, v)

define descend(n : Real, stop : Real, p : Real, scale : Real) : Real !{cursor} =
    if n > 0.0 then
        let step <- perform cursor.advance(p + n)
        let rest <- descend(n - 1.0, stop, p, scale)
        post(step, rest, scale)
    else
        if stop > 0.0 then
            perform cursor.halt(p)
        else
            perform cursor.advance(p)

define execute(n : Real, stop : Real, p : Real, scale : Real, initial : Real) : Real !{} =
    handle cursor with threaded(initial) in
        descend(n, stop, p, scale)

define suffix(value : Real) : Real !{score} =
    perform score.add(weight(2.0 * value))
    return value

program measured(n : Real, stop : Real, p : Real, scale : Real, initial : Real) : UnitInput -> Output
    let value <- execute(n, stop, p, scale, initial)
    let scored <- suffix(value)
    return scored

export measured
"""
_NAMES = ("n", "stop", "p", "scale", "initial")
_POINTS = (
    tuple(map(Fraction, ("5/2", "1/2", "3/4", 0, "1/4"))),
    tuple(map(Fraction, ("5/2", "-1/2", "3/4", 2, "1/4"))),
    tuple(map(Fraction, ("-1/2", "1/2", "3/4", 0, "1/4"))),
    tuple(map(Fraction, ("-1/2", "-1/2", "3/4", 2, "1/4"))),
)
_DIRECTION = (2, -3, 1, -2, 3)


def _entry(module, name):
    return next(item for item in module.computations if item.name == name)


def _oracle(point):
    n, stop, p, scale, initial = point
    depth = max(0, ceil(n))

    def state(level):
        return initial + level * (2 * (p + n) - level + 1)

    final_state = state(depth)
    if stop > 0:
        return 3 * final_state + 5 * p, (6 * depth, 0, 6 * depth + 5, 0, 3)
    reply_sum = sum(2**i * (state(i) + p + n - i) for i in range(depth))
    offset = 2**depth * (final_state + p)
    value = 7 * (offset + 3 * reply_sum / scale) + 11 * (final_state + 2 * p)
    reply_gradient = sum(2**i * (2 * i + 1) for i in range(depth))
    stop_gradient = 7 * (2**depth * 2 * depth + 3 * reply_gradient / scale)
    return value, (
        stop_gradient + 22 * depth,
        0,
        stop_gradient + 7 * 2**depth + 22 * (depth + 1),
        -21 * reply_sum / scale**2,
        7 * (2**depth + 3 * (2**depth - 1) / scale) + 11,
    )


def _inputs(point):
    return tuple(
        torch.tensor(float(value), requires_grad=True, dtype=torch.float64)
        for value in point
    )


def _adjoint(output, inputs):
    return tuple(
        Fraction(item.item()) if item is not None else Fraction(0)
        for item in torch.autograd.grad(
            output, inputs, allow_unused=True, retain_graph=True
        )
    )


def _run(graph, inputs):
    return run_program(
        graph,
        "measured",
        data=dict(zip(_NAMES, inputs, strict=True)),
        sites={},
        numbers=NumberDomain.of(inputs[0]),
    )


def _score_addresses(run):
    return [
        event.detail["address"]
        for event in run.result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(SCORE_ADD)
    ]


@pytest.fixture(scope="module")
def checked():
    authored = parse(_SOURCE)
    compiler = Compiler(authored)
    raw = compiler.qiec_module
    assert raw is not None
    entry = _entry(raw, "execute")
    handler = raw.handlers[0]
    assert classify_handler_carrier(raw, handler.id).kind == "tail-or-abort"
    compiled = specialize_recursive_state(raw, entry.id)
    report = discharge_module(raw)
    assert report.obstacle("execute") is None and report.module == compiled
    (rewrite,) = report.rewrites
    assert rewrite.computation == entry.id and rewrite.method == "recursive-state"
    assert len(rewrite.companions) == 1
    restored = loads(dumps(compiled))
    assert restored == compiled
    assert len(compiled.families) == len(raw.families) + 1
    assert len(compiled.constructors) == len(raw.constructors) + 2
    return authored, raw, compiled, restored


@pytest.mark.parametrize("point", _POINTS)
def test_abort_propagation_matches_closed_form_gradient_and_outward_trace(
    checked, point
):
    _, raw, compiled, restored = checked
    expected, gradient = _oracle(point)
    tangent = sum(dx * seed for dx, seed in zip(gradient, _DIRECTION, strict=True))
    site = _entry(raw, "suffix").body.first.request.origin.static_site
    depth = max(0, ceil(point[0]))
    suffix = (2 * depth + 5) if point[1] > 0 else (3 * depth + 6)
    address = (str(site), (("call", "measured#1"), ("call", f"suffix#{suffix}")), ())
    for graph in (raw, compiled, restored):
        assert exact_gradient(graph, "execute", point) == ExactGradient(
            expected, gradient
        )
        assert exact_jvp(graph, "execute", point, _DIRECTION) == ExactJvp(
            expected, tangent
        )
        arguments = _inputs(point)
        result = _run(graph, arguments)
        assert Fraction(result.value.item()) == expected
        assert Fraction(result.log_joint.item()) == 2 * expected
        assert _score_addresses(result) == [address]
        assert _adjoint(result.value, arguments) == gradient
        assert _adjoint(result.log_joint, arguments) == tuple(2 * x for x in gradient)


def test_abort_keeps_partial_suffix_lazy_and_rejects_resuming_mutation(checked):
    _, raw, compiled, _ = checked
    point = _POINTS[0]
    for graph in (raw, compiled):
        assert run_named(graph, "execute", tuple(map(float, point))).value == 45
        with pytest.raises(ExecutionFailure, match="div_real divides by zero"):
            run_named(graph, "execute", (2.5, -0.5, 0.75, 0.0, 0.25))
        with pytest.raises(JvpBoundaryError):
            exact_gradient(
                graph, "execute", (Fraction(5, 2), 0, Fraction(3, 4), 2, Fraction(1, 4))
            )

    resumed = _SOURCE.replace(
        "halt(v : Real) resumes 0 =>\n        terminal(s, v)",
        "halt(v : Real) resumes 1 =>\n        let answer <- terminal(s, v)\n        resume(answer)",
    )
    mutated = Compiler(parse(resumed)).qiec_module
    assert mutated is not None
    with pytest.raises(ExecutionFailure, match="div_real divides by zero"):
        run_named(mutated, "execute", tuple(map(float, point)))


def test_wrong_abort_exit_and_stale_state_separate_the_oracle(checked):
    _, _, compiled, _ = checked
    entry = _entry(compiled, "execute")
    final = _entry(compiled, "finish")

    def apply_return_to_abort(term):
        if isinstance(term, Bind):
            return term.with_(then=apply_return_to_abort(term.then))
        assert isinstance(term, Case)
        continued, aborted = term.branches
        wrong = Call(
            callee=final.id,
            name=final.name,
            static_arguments=(),
            arguments=(
                Var(local=aborted.fields[0]),
                LiteralValue(type=REAL, value=0.0),
            ),
            result_type=REAL,
            effects=EMPTY_ROW,
            origin=final.origin,
        )
        return term.with_(branches=(continued, aborted.with_(body=wrong)))

    mutated = compiled.with_(
        computations=tuple(
            item.with_(body=apply_return_to_abort(item.body))
            if item.id == entry.id
            else item
            for item in compiled.computations
        )
    )
    validate_module(mutated)
    point = _POINTS[0]
    value, gradient = _oracle(point)
    wrong = exact_gradient(mutated, "execute", point)
    assert (wrong.value, wrong.gradient) == (7 * value, tuple(7 * x for x in gradient))
    assert wrong != ExactGradient(value, gradient)
    assert _score_addresses(_run(mutated, _inputs(point))) != _score_addresses(
        _run(compiled, _inputs(point))
    )

    stale = Compiler(
        parse(_SOURCE.replace("with (s + 2.0 * v)", "with (s)"))
    ).qiec_module
    assert stale is not None
    stale = specialize_recursive_state(stale, _entry(stale, "execute").id)
    wrong = exact_gradient(stale, "execute", point)
    assert (wrong.value, wrong.gradient) == (Fraction(9, 2), (0, 0, 5, 0, 3))
    assert wrong != ExactGradient(value, gradient)


def test_public_pyro_selects_abortable_state_stage_and_executes_it(checked):
    pyro = pytest.importorskip("pyro")
    authored, raw, _, _ = checked
    plan = _prepare_target(authored, "pyro")
    explicit_raw = _emit_target(plan.with_(module=_lower_target_ir(raw)), "pyro")
    raw_namespace = {}
    exec(explicit_raw, raw_namespace)
    assert raw_namespace["model"](*_inputs(_POINTS[0])).item() == 45

    owner = Compiler(authored).effect_plan("measured")
    code = transpile(authored, target="pyro")
    receipt = owner.target_evidence("pyro")
    assert receipt.projection == "program-plan"
    assert receipt.helper_projection == "discharged"
    assert receipt.artifact_digest == sha256(code).hexdigest()
    assert receipt.external_derivative.missing == ("external derivative unverified",)
    assert owner.verify_target_evidence(loads(dumps(receipt))) == receipt
    site = _entry(raw, "suffix").body.first.request.origin.static_site
    namespace = {}
    exec(code, namespace)
    for point in _POINTS:
        value, gradient = _oracle(point)
        arguments = _inputs(point)
        trace = pyro.poutine.trace(namespace["model"]).get_trace(*arguments)
        returned = trace.nodes["_RETURN"]["value"]
        assert Fraction(returned.item()) == value
        assert _adjoint(returned, arguments) == gradient
        assert Fraction(trace.log_prob_sum().item()) == 2 * value
        assert _adjoint(trace.log_prob_sum(), arguments) == tuple(
            2 * x for x in gradient
        )
        assert trace.nodes["score"]["infer"]["qiec_address"] == (str(site), (), ())


def test_named_program_receipt_uses_public_pyro_helper_namespace():
    parsed = parse(_SOURCE)
    module_name = "named-program-receipt"
    owner = Compiler(parsed, module_name=module_name).effect_plan("measured")
    public = transpile(parsed, target="pyro")
    preparation = _prepare_target(parsed, "pyro")
    assert preparation.module.module != owner.bundle.module.module
    assert b"def qiec_execute" in public
    standalone_source = _lower_target_ir(owner.bundle.module)
    source_ids = {item.id.text for item in standalone_source.computations}
    emitted_ids = {item.id.text for item in preparation.module.computations}
    assert not source_ids & emitted_ids
    default = Compiler(parsed).effect_plan("measured").target_evidence("pyro")

    receipt = loads(dumps(owner.target_evidence("pyro")))
    assert receipt.helper_projection == default.helper_projection == "discharged"
    assert (
        receipt.artifact_digest == default.artifact_digest == sha256(public).hexdigest()
    )
    independent = Compiler(parse(_SOURCE), module_name=module_name).effect_plan(
        "measured"
    )
    assert independent.verify_target_evidence(receipt) == receipt

    legacy_wrong = receipt.with_(helper_projection="source")
    assert dumps(loads(dumps(legacy_wrong))) == dumps(legacy_wrong)
    with pytest.raises(ValueError, match="emitted stages or bytes differ"):
        independent.verify_target_evidence(legacy_wrong)


def test_emitted_helper_preserves_full_outward_score_address_at_program_boundary():
    pyro = pytest.importorskip("pyro")
    declarations, program = _SOURCE.split("program measured", 1)
    wrapped = """
define wrapped(n : Real, stop : Real, p : Real, scale : Real, initial : Real) : Real !{score} =
    let value <- execute(n, stop, p, scale, initial)
    suffix(value)

"""
    program = program.replace(
        "let value <- execute(n, stop, p, scale, initial)\n    let scored <- suffix(value)",
        "let scored <- wrapped(n, stop, p, scale, initial)",
    )
    authored = parse(declarations + wrapped + "program measured" + program)
    owner = Compiler(authored).effect_plan("measured")
    raw = owner.bundle.module
    site = _entry(raw, "suffix").body.first.request.origin.static_site
    namespace = {}
    exec(transpile(authored, target="pyro"), namespace)

    for point in _POINTS:
        arguments = _inputs(point)
        trace = pyro.poutine.trace(namespace["model"]).get_trace(*arguments)
        trace.compute_log_prob()
        ((name, factor),) = (
            (name, node)
            for name, node in trace.nodes.items()
            if node["type"] == "sample"
        )
        assert name == "score"
        depth = max(0, ceil(point[0]))
        serial = (2 * depth + 6) if point[1] > 0 else (3 * depth + 7)
        native = (str(site), (("call", "measured#1"), ("call", f"suffix#{serial}")), ())
        # The program's IRCall enters the helper directly. Native execution
        # enters ProgramEntry and then its helper, advancing the serial twice.
        emitted = (str(site), (("call", f"suffix#{serial - 2}"),), ())
        assert factor["infer"]["qiec_address"] == emitted
        for graph in (raw, owner.discharge.module):
            assert _score_addresses(_run(graph, _inputs(point))) == [native]
        value, gradient = _oracle(point)
        assert Fraction(factor["log_prob"].item()) == 2 * value
        assert _adjoint(factor["log_prob"], arguments) == tuple(2 * x for x in gradient)


def test_standalone_stage_reports_a_mixture_of_original_and_discharged_handlers():
    pytest.importorskip("pyro")
    source = (
        _SOURCE.split("program measured", 1)[0]
        + """
handler direct for Cursor : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    advance(v : Real) resumes 1 =>
        resume(v)
    halt(v : Real) resumes 1 =>
        resume(v)

define keep(x : Real) : Real !{} =
    handle cursor with direct in
        perform cursor.advance(x)

define both(n : Real, stop : Real, p : Real, scale : Real, initial : Real) : Real !{} =
    let answer <- execute(n, stop, p, scale, initial)
    keep(answer)
"""
    )
    authored = parse(source)
    compiler = Compiler(authored)
    owner = compiler.effect_plan("both")
    module = owner.bundle.module
    expected = _oracle(_POINTS[0])
    report = owner.check_target("pyro", arguments=_POINTS[0], direction=_DIRECTION)
    assert report.projection == "discharged"
    stages = {item.computation: item for item in report.stages}
    assert stages[_entry(module, "execute").id].stage == "recursive-state"
    assert stages[_entry(module, "keep").id].stage == "source-handler"
    assert report.native_jvp is not None and report.native_jvp.source == (
        report.native_jvp.staged
    )
    code = transpile(authored, target="pyro")
    receipt = owner.target_evidence("pyro")
    assert receipt.artifact_digest == sha256(code).hexdigest()
    assert owner.verify_target_evidence(loads(dumps(receipt))) == receipt
    namespace = {}
    exec(code, namespace)
    arguments = _inputs(_POINTS[0])
    result = namespace["qiec_both"](*arguments)
    assert (Fraction(result.item()), _adjoint(result, arguments)) == expected


def _specialized_terms(raw, compiled):
    original = {item.id for item in raw.computations}
    companions = tuple(
        item for item in compiled.computations if item.id not in original
    )
    return sum(
        sum(1 for _ in _terms(item.body))
        for item in (_entry(compiled, "execute"), *companions)
    )


def test_abortable_companion_construction_and_replay_costs(checked, monkeypatch):
    _, raw, compiled, _ = checked
    entry = _entry(raw, "execute")
    terms = _specialized_terms(raw, compiled)
    charged = terms + 3  # One family and its two declarations.
    assert specialize_recursive_state(raw, entry.id, max_terms=charged) == compiled
    with pytest.raises(StateSpecializationLimit, match=f"bound of {charged - 1}"):
        specialize_recursive_state(raw, entry.id, max_terms=charged - 1)

    evaluate = Evaluator.evaluate_validated
    steps = []

    def count(machine, *args, **kwargs):
        answer = evaluate(machine, *args, **kwargs)
        steps.append(machine._steps)
        return answer

    monkeypatch.setattr(Evaluator, "evaluate_validated", count)
    for graph in (raw, compiled):
        for stop in (-0.5, 0.5):
            measurements = []
            for depth in (0, 1, 4, 16):
                begin = len(steps)
                run_named(
                    graph, "execute", (depth - 0.5, stop, 0.75, 2.0, 0.25), fuel=10_000
                )
                assert len(steps) == begin + 1
                measurements.append(steps[-1])
            intercept, first, *_ = measurements
            assert first > intercept
            assert measurements == [
                intercept + depth * (first - intercept) for depth in (0, 1, 4, 16)
            ]


def test_abortable_construction_scales_with_authored_requests():
    sizes = (0, 1, 4, 12)
    terms = []
    for count in sizes:
        requests = "".join(
            f"        let extra_{index} <- perform cursor.advance(p)\n"
            for index in range(count)
        )
        source = _SOURCE.replace(
            "        descend(n, stop, p, scale)\n",
            requests + "        descend(n, stop, p, scale)\n",
        )
        raw = Compiler(parse(source)).qiec_module
        assert raw is not None
        entry = _entry(raw, "execute")
        assert isinstance(entry.body, Handle)
        assert sum(1 for _ in _terms(entry.body.computation)) == 1 + 2 * count

        compiled = specialize_recursive_state(raw, entry.id)
        assert len(compiled.computations) == len(raw.computations) + 1
        assert len(compiled.families) == len(raw.families) + 1
        assert len(compiled.constructors) == len(raw.constructors) + 2
        terms.append(_specialized_terms(raw, compiled))

        for n, stop, p, scale, initial in _POINTS[:2]:
            point = (n, stop, p, scale, initial)
            shifted = (n, stop, p, scale, initial + 2 * count * p)
            value, (dn, ds, dp, dk, di) = _oracle(shifted)
            expected = ExactGradient(value, (dn, ds, dp + 2 * count * di, dk, di))
            for graph in (raw, compiled):
                assert exact_gradient(graph, "execute", point) == expected

        if count == sizes[-1]:
            charged = terms[-1] + 3
            assert specialize_recursive_state(raw, entry.id, max_terms=charged) == (
                compiled
            )
            with pytest.raises(
                StateSpecializationLimit, match=f"bound of {charged - 1}"
            ):
                specialize_recursive_state(raw, entry.id, max_terms=charged - 1)

    # Each request emits a five-term tagged bind and a seven-term transition.
    assert terms == [terms[0] + 12 * count for count in sizes]


@pytest.mark.parametrize(("operation", "grade"), (("halt", "0"), ("advance", "1")))
def test_refused_affine_shape_preserves_reference_fallback(operation, grade):
    source = _SOURCE.replace(
        f"{operation}(v : Real) resumes {grade}", f"{operation}(v : Real) resumes aff"
    )
    compiler = Compiler(parse(source))
    module = compiler.qiec_module
    assert module is not None
    target = _entry(module, "execute")
    with pytest.raises(
        StateSpecializationUnsupported, match="linear grade or zero grade"
    ):
        specialize_recursive_state(module, target.id)
    report = discharge_module(module)
    assert report.obstacle("execute").kind == "recursion"
    assert project_for_target(module, report, "pyro") == _lower_target_ir(module)
    assert compiler.effect_plan("measured").check_target("pyro").helper_projection == (
        "source"
    )


def test_multiple_installations_keep_distinct_families_for_heterogeneous_results():
    source = """
effect Capped
    advance : Real -> Unit
    halt : Real -> Unit

instance cell : Capped

handler threaded for Capped : Real -> (Real * Real) with (state : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return (value, state)
    advance(delta : Real) resumes 1 =>
        resume() with (state + delta)
    halt(answer : Real) resumes 0 =>
        return (answer, state)

define descend(n : Real, stop : Real) : Real !{cell} =
    if n > 0.0 then
        let updated <- perform cell.advance(2.0)
        descend(n - 1.0, stop)
    else
        if stop > 0.0 then
            let abandoned <- perform cell.halt(19.0)
            return -999.0
        else
            return 42.0

define first(n : Real, stop : Real) : (Real * Real) !{} =
    handle cell with threaded(1.0) in
        descend(n, stop)

define second(n : Real, stop : Real) : (Real * Real) !{} =
    handle cell with threaded(4.0) in
        descend(n, stop)
"""
    raw = Compiler(parse(source)).qiec_module
    assert raw is not None
    discharged = discharge_module(raw)
    staged = discharged.module
    assert discharged.obstacles == ()
    assert [item.computation for item in discharged.rewrites] == [
        _entry(raw, name).id for name in ("first", "second")
    ]
    assert all(len(item.companions) == 1 for item in discharged.rewrites)
    assert len(staged.families) == 4 and len(staged.constructors) == 8
    assert len({family.id for family in staged.families}) == 4
    assert loads(dumps(staged)) == staged
    for graph in (raw, staged):
        for name, state in (("first", 5), ("second", 8)):
            for stop, answer in ((0.5, 19), (-0.5, 42)):
                result = run_named(graph, name, (1.5, stop)).value
                assert tuple(map(float, result)) == (answer, state)
