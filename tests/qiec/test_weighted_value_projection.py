"""Check exact weighted suffix values, syntax and repeated occurrence costs."""

from dataclasses import replace

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    Call,
    FiniteLawLimit,
    FiniteLawUnsupported,
    LiteralValue,
    TupleValue,
    BOOL,
    WeightedValueRequest,
    dumps,
    loads,
    run_named,
    validate_module,
)
from quivers.qiec import weighted_value_projection as implementation
from quivers.qiec.execution import host_value
from tests.qiec import test_finite_elimination as fixture


def _source(depth, captures, *, ranked=False):
    source = fixture._ternary_weighted_source(depth, ranked=ranked)
    start = source.index("        let v0 <- resume")
    stop = source.index("\ndefine initial", start)
    source = (
        source[:start]
        + "        resume [(false, false), (true, false), (true, false)] using (add, multiply)\n"
        + source[stop:]
    )
    source = source.replace("c <- weight(ordered,", "c <- coefficient(ordered,")
    source = source.replace(", (false, true))", ", (true, false))")
    source += """
define coefficient(ordered : Bool, state : (Bool * Bool), tag : (Bool * Bool)) : (Bool * Bool * Bool * Bool) !{} =
    if ordered then
        return (false, false, false, true)
    else
        return (true, false, false, true)

define untouched(x : Bool) : Bool !{} =
    return x
"""
    extra = tuple(f"capture{i}" for i in range(captures - 1))
    source = source.replace(
        "ordered : Bool", "ordered : Bool" + "".join(f", {p} : Bool" for p in extra)
    )
    inserted = "ordered" + "".join(f", {p}" for p in extra)
    return source.replace("(ordered,", f"({inserted},").replace(
        "initial(ordered)", f"initial({inserted})"
    )


def _plan(depth, captures, *, ranked=False):
    compiler = Compiler(
        parse(_source(depth, captures, ranked=ranked)),
        module_name="weighted-value-proof",
    )
    plan = compiler.effect_plan("chain")
    names = {item.name: item.id for item in plan.bundle.module.computations}
    return (
        plan,
        WeightedValueRequest(plan.computation, names["add"], names["multiply"]),
        names,
    )


def _role(computation):
    path = computation.origin.structural_path
    return path[-3] if len(path) >= 4 and path[-4] == "weighted-value" else None


def _chain_terms(body):
    while isinstance(body, Bind):
        yield body.first
        body = body.then
    yield body


@pytest.mark.parametrize(("depth", "captures"), ((2, 1), (3, 1), (3, 3), (5, 3)))
def test_ordered_source_projection_executes_every_occurrence_with_counted_capture_slots(
    depth, captures
):
    plan, request, names = _plan(depth, captures)
    ordinary = dumps(plan.target_evidence("pyro"))
    projection = plan.select_weighted_value(request)
    assert projection.stage == "weighted-shared-value"
    assert len(projection.request_sites) == depth
    assert len(set(projection.resume_sites)) == 3
    assert plan.verify_weighted_value_projection(request, projection) == projection
    compact = projection.executable
    assert compact is not plan.bundle.module
    assert not compact.handlers and not compact.entries
    assert names["untouched"] not in {item.id for item in compact.computations}
    assert dumps(plan.target_evidence("pyro")) == ordinary

    layers = [item for item in compact.computations if _role(item) == "suffix"]
    (combiner,) = [item for item in compact.computations if _role(item) == "combine"]
    assert len(layers) == depth + 1
    assert len(combiner.parameters) == 6
    assert all(len(item.parameters) == captures + 1 for item in layers)
    layer_argument_slots = sum(
        len(term.arguments)
        for layer in layers[:-1]
        for term in _chain_terms(layer.body)
        if isinstance(term, Call)
    )
    assert layer_argument_slots == depth * 3 * (3 * captures + 7)
    assert projection.cost.outer_operands == captures * (9 * depth + 3)
    leaves = 3**depth
    requests = (leaves - 1) // 2
    assert (
        projection.cost.requests,
        projection.cost.occurrences,
        projection.cost.leaves,
    ) == (requests, 3 * requests, leaves)
    restored = loads(dumps(compact))
    assert validate_module(restored)
    for ordered in (False, True):
        point = (ordered, *((True,) * (captures - 1)))
        expected = fixture._enumerate_ternary_matrix_words(depth, ordered)
        raw = run_named(plan.bundle.module, "chain", point, fuel=1_000_000)
        observed = run_named(restored, "chain", point, fuel=1_000_000)
        assert host_value(raw.value) == host_value(observed.value) == expected
        assert projection.run(point, fuel=1_000_000) == expected
        dynamic = [
            event.detail["callee"]
            for event in observed.trace
            if event.event == "call.entered"
        ]
        assert dynamic.count(str(layers[-1].id)) == leaves
        assert dynamic.count(str(combiner.id)) == requests
        suffixes = {str(item.id) for item in layers}
        assert sum(key in suffixes for key in dynamic) == 1 + 3 * requests


@pytest.mark.parametrize("captures", (1, 4))
def test_retained_whole_syntax_is_linear_in_written_depth(captures):
    costs = []
    for depth in (2, 4, 8):
        plan, request, _ = _plan(depth, captures)
        costs.append(plan.select_weighted_value(request).cost)
    slope = captures + 2 + 25 + 9 + 3 * (3 * captures + 7)
    assert costs[1].syntax_nodes - costs[0].syntax_nodes == 2 * slope
    assert costs[2].syntax_nodes - costs[1].syntax_nodes == 4 * slope
    assert costs[-1].occurrences > 2 * costs[-1].syntax_nodes


def test_limits_refuse_before_materialization_and_fuel_is_independent(monkeypatch):
    plan, request, _ = _plan(3, 2)
    reference = plan.select_weighted_value(request)
    bounded = replace(
        request,
        max_syntax_nodes=reference.cost.syntax_nodes,
        max_occurrences=reference.cost.occurrences,
    )
    assert plan.select_weighted_value(bounded).cost == reference.cost
    with pytest.raises(FiniteLawLimit, match="fuel exhausted"):
        reference.run((True, False), fuel=1)

    monkeypatch.setattr(
        implementation,
        "_materialize",
        lambda *_: pytest.fail("bounds must refuse before graph materialization"),
    )
    with pytest.raises(FiniteLawLimit, match="syntax nodes"):
        plan.select_weighted_value(
            replace(bounded, max_syntax_nodes=bounded.max_syntax_nodes - 1)
        )
    with pytest.raises(FiniteLawLimit, match="continuation occurrences"):
        plan.select_weighted_value(
            replace(bounded, max_occurrences=bounded.max_occurrences - 1)
        )


def test_same_typed_order_and_occurrence_mutations_break_the_checked_value():
    plan, request, _ = _plan(2, 1)
    selected = plan.select_weighted_value(request)
    (combiner,) = [
        item for item in selected.executable.computations if _role(item) == "combine"
    ]
    point = (True,)
    expected = fixture._enumerate_ternary_matrix_words(2, True)
    assert selected.run(point) == expected

    zero = TupleValue(
        items=(LiteralValue(type=BOOL, value=False),) * 4,
        result_type=combiner.parameters[2].type,
    )

    def change(term, *, drop):
        if isinstance(term, Call):
            if drop and term.callee == combiner.id:
                return term.with_(
                    arguments=(*term.arguments[:2], zero, *term.arguments[3:])
                )
            if not drop and term.callee == request.action:
                return term.with_(arguments=tuple(reversed(term.arguments)))
        if isinstance(term, Bind):
            return term.with_(
                first=change(term.first, drop=drop), then=change(term.then, drop=drop)
            )
        return term

    for drop, oracle in (
        (False, fixture._enumerate_ternary_matrix_words(2, True, reverse=True)),
        (True, fixture._enumerate_ternary_matrix_words(2, True, omit=True)),
    ):
        assert oracle != expected
        wrong = selected.executable.with_(
            computations=tuple(
                item.with_(body=change(item.body, drop=drop))
                if _role(item) == ("suffix" if drop else "combine")
                else item
                for item in selected.executable.computations
            )
        )
        validate_module(wrong)
        altered = replace(selected, executable=wrong)
        assert altered.run(point) == oracle
        with pytest.raises(
            ValueError, match="differs from the checked source or request"
        ):
            plan.verify_weighted_value_projection(request, altered)


def test_scope_refusals_distinguish_operators_address_and_ranked_tabulation():
    plan, request, names = _plan(2, 1)
    with pytest.raises(ValueError, match="checked source entry"):
        plan.select_weighted_value(replace(request, computation=names["untouched"]))
    with pytest.raises(FiniteLawUnsupported, match="only the returned value"):
        plan.select_weighted_value(replace(request, observation="addressed-trace"))
    with pytest.raises(FiniteLawUnsupported, match="nominal algebra operations"):
        plan.select_weighted_value(replace(request, action=names["add"]))
    ranked, ranked_request, _ = _plan(2, 1, ranked=True)
    with pytest.raises(FiniteLawUnsupported, match="unrolled weighted chain"):
        ranked.select_weighted_value(ranked_request)


def test_source_binding_rejects_an_unchanged_executable_for_altered_source():
    plan, request, _ = _plan(2, 1)
    selected = plan.select_weighted_value(request)
    changed = _source(2, 1).replace(
        "define untouched(x : Bool) : Bool !{} =\n    return x",
        "define untouched(x : Bool) : Bool !{} =\n    return false",
    )
    independent = Compiler(
        parse(changed), module_name="weighted-value-proof"
    ).effect_plan("chain")
    independently_selected = independent.select_weighted_value(request)
    assert dumps(independently_selected.executable) == dumps(selected.executable)
    assert independently_selected.source_digest != selected.source_digest
    with pytest.raises(ValueError, match="differs from the checked source or request"):
        independent.verify_weighted_value_projection(request, selected)


def test_masked_request_in_a_named_transition_refuses_before_execution():
    source = _source(2, 1)
    start = source.index("\n", source.index("define advance(")) + 1
    stop = source.index("\ndefine finish", start)
    body = "".join(
        "    " + line for line in source[start:stop].splitlines(keepends=True)
    )
    source = (
        source[:start]
        + "    handle audit with reply in\n"
        + "        let ignored <- perform audit.tick(ordered)\n"
        + body
        + source[stop:]
        + """
effect Audit
    tick : Bool -> Bool

instance audit : Audit

handler reply for Audit : (Bool * Bool) -> (Bool * Bool) [coverage=total, forwards=none, implementation=authored]
    tick(value : Bool) resumes 1 =>
        resume(value)
"""
    )
    compiler = Compiler(parse(source))
    plan = compiler.effect_plan("chain")
    names = {item.name: item.id for item in plan.bundle.module.computations}
    request = WeightedValueRequest(plan.computation, names["add"], names["multiply"])
    assert host_value(run_named(plan.bundle.module, "chain", (True,)).value) == (
        fixture._enumerate_ternary_matrix_words(2, True)
    )
    with pytest.raises(FiniteLawUnsupported, match="advance.*effect or handler"):
        plan.select_weighted_value(request)
