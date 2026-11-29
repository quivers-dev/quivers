"""Compare the checked weighted stages on their common finite observation."""

import pytest

from quivers.qiec import (
    FiniteSourceFactor,
    WeightedValueRequest,
    eliminate_finite_source,
    run_named,
)
from tests.qiec import test_effect_ranked_elimination as ranked
from tests.qiec import test_finite_elimination as finite
from tests.qiec import test_weighted_value_projection as weighted


def _observe_stages(plan, request, algebra, axes, points):
    source = plan.bundle.module
    discharged = plan.discharge
    assert discharged.module != source
    assert discharged.obstacle("chain") is None
    assert any(
        row.computation == plan.computation and row.method == "handler-discharge"
        for row in discharged.rewrites
    )
    shared = plan.select_weighted_value(request)
    assert shared.stage == "weighted-shared-value"
    assert shared.executable != discharged.module
    eliminated = eliminate_finite_source(
        source,
        algebra,
        (FiniteSourceFactor(axes, plan.computation),),
        axes,
        discharge_weighted_handlers=True,
    )
    assert eliminated.weighted_chain_computations == (plan.computation,)
    assert eliminated.discharged_computations == ()
    values = {
        route: tuple(run_named(graph, "chain", point).value for point in points)
        for route, graph in (
            ("reference", source),
            ("ordinary", discharged.module),
            ("weighted-shared-value", shared.executable),
        )
    }
    values["eliminated"] = eliminated.result.factor.cells
    return values


def test_weighted_stages_agree_on_ordered_product_with_repeated_responses():
    plan, request, _ = weighted._plan(2, 1)
    points = ((False,), (True,))
    expected = tuple(
        finite._enumerate_ternary_matrix_words(2, flag) for (flag,) in points
    )
    assert expected[0] != expected[1]
    algebra = finite._algebra(plan.bundle.module, finite._EMPTY, finite._IDENTITY)
    actual = _observe_stages(plan, request, algebra, ("ordered",), points)
    for route, result in actual.items():
        assert result == expected, route


def _unrolled_dual_source():
    header = ranked._dual_source().split("define loop(", 1)[0]
    return (
        header
        + """
define chain() : Bool * Bool !{} =
    handle choice with sum_weights in
        let state <- initial()
        let wl <- weight(state, false)
        let wr <- weight(state, true)
        let b <- perform choice.pick(wl, wr)
        let next_state <- advance(state, b)
        finish(next_state)
"""
    )


@pytest.mark.parametrize("retain_tangent", (True, False))
def test_weighted_stages_detect_loss_of_a_zero_primal_weight_tangent(retain_tangent):
    source = _unrolled_dual_source()
    if not retain_tangent:
        original = source
        source = source.replace("return (false, b)", "return (false, false)")
        assert source != original
    plan, algebra, names = ranked._plan(source, (False, False), (True, False))
    request = WeightedValueRequest(plan.computation, names["add"], names["multiply"])
    actual = _observe_stages(plan, request, algebra, (), ((),))

    # Over F2[ε]/(ε²), the two written responses contribute 0 and ε.
    # The mutation replaces the second coefficient with 0 at the same primal.
    oracle = ((False, retain_tangent),)
    for route, result in actual.items():
        assert result == oracle, route


def test_weighted_value_routes_erase_internal_requests_in_the_same_source():
    plan, request, _ = weighted._plan(2, 1)
    shared = plan.select_weighted_value(request)
    reference, discharged, compact = (
        run_named(graph, "chain", (True,))
        for graph in (
            plan.bundle.module,
            plan.discharge.module,
            shared.executable,
        )
    )
    assert reference.value == discharged.value == compact.value
    requests = tuple(
        event.detail["address"]
        for event in reference.trace
        if event.event == "operation.requested"
    )
    first, second = map(str, shared.request_sites)
    assert tuple((address[0], address[2]) for address in requests) == (
        (first, ()),
        *((second, (shot,)) for shot in range(3)),
    )
    for staged in (discharged, compact):
        assert all(event.event != "operation.requested" for event in staged.trace)
