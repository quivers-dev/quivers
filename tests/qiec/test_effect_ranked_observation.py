"""Select native ranked stages according to the requested observation."""

from dataclasses import replace
from itertools import product

import pytest

from quivers.qiec import (
    EffectPlan,
    ExecutionFailure,
    FiniteAlgebra,
    FiniteAlgebraLawError,
    FiniteEliminationWork,
    FiniteLawLimit,
    dumps,
    run_named,
)
from quivers.qiec import effect_plan
from tests.qiec.test_effect_ranked_elimination import _dual_source, _plan
from tests.qiec.test_ranked_weighted_addresses import _SOURCE, _fixture


def _operation_addresses(result):
    return tuple(
        event.detail["address"]
        for event in result.trace
        if event.event == "operation.requested"
    )


def test_selected_answer_tabulation_and_executed_addressed_trace(monkeypatch):
    plan, algebra = _fixture()
    source = plan.bundle.module
    original_stages = plan.stages
    ordinary_receipt = dumps(plan.target_evidence("church"))
    oracle = run_named(source, "ranked")

    def unavailable(*_args, **_kwargs):
        pytest.fail("the unselected root stage executed")

    with monkeypatch.context() as selection:
        selection.setattr(effect_plan, "run_named", unavailable)
        stage, answer = plan.check_ranked_weighted_observation(
            algebra, observation="finite-answer", max_weighted_state_cells=5
        )
    assert stage == answer.stage == "ranked-weighted-state-tabulation"

    with monkeypatch.context() as selection:
        selection.setattr(EffectPlan, "check_ranked_weighted_elimination", unavailable)
        stage, observed = plan.check_ranked_weighted_observation(
            algebra, observation="addressed-trace", max_weighted_state_cells=4
        )
    assert stage == "reference"
    assert observed.to_data() == oracle.to_data()

    # For two successive ternary choices, each word contributes its Boolean
    # disjunction with unit weight. The two true alternatives are distinct.
    responses = (False, True, True)
    words = tuple(product(responses, repeat=2))
    accepted = sum(map(any, words))
    expected = bool(accepted % 2)
    assert (len(words), accepted, expected) == (9, 8, False)
    assert bool(observed.value) is expected
    assert answer.tabulation.result.factor.cells == (expected,)

    # Initial state, two states after the first choice, two terminal states.
    # Each nonterminal row has three weights and three next-state evaluations.
    table = answer.tabulation
    assert table.weighted_chain_state_cells == 1 + 2 + 2
    assert table.weighted_chain_helper_calls == 1 + 2 * 3 * 3 + 2
    assert table.weighted_chain_work == FiniteEliminationWork(3 * 2, 3 * 3)
    assert table.result.proof.algebra == algebra
    addresses = _operation_addresses(observed)
    assert tuple(address[2] for address in addresses) == ((), (0,), (1,), (2,))
    assert {address[0] for address in addresses} == {str(answer.addresses.request_site)}
    assert sum(e.event == "resumption.invoked" for e in observed.trace) == 12
    assert plan.stages == original_stages
    assert dumps(plan.target_evidence("church")) == ordinary_receipt


def test_same_result_and_projected_addresses_do_not_determine_dynamic_frames():
    first, algebra = _fixture()
    changed_source = (
        _SOURCE.replace("        identity(seen)\n", "        extra_identity(seen)\n")
        + """
define extra_identity(seen : Bool) : Bool !{} =
    identity(seen)
"""
    )
    changed, changed_algebra = _fixture(changed_source)
    _, answer = first.check_ranked_weighted_observation(
        algebra, observation="finite-answer"
    )
    _, alternative = changed.check_ranked_weighted_observation(
        changed_algebra, observation="finite-answer"
    )
    assert first.computation == changed.computation
    assert answer.tabulation.result.factor == alternative.tabulation.result.factor
    assert (
        answer.tabulation.weighted_chain_work
        == alternative.tabulation.weighted_chain_work
    )
    assert (
        replace(alternative.addresses, source_digest=answer.addresses.source_digest)
        == answer.addresses
    )

    _, reference = first.check_ranked_weighted_observation(
        algebra, observation="addressed-trace"
    )
    _, different = changed.check_ranked_weighted_observation(
        changed_algebra, observation="addressed-trace"
    )
    assert not bool(reference.value) and not bool(different.value)
    old = _operation_addresses(reference)
    actual = _operation_addresses(different)
    assert [(a[0], a[2]) for a in old] == [(a[0], a[2]) for a in actual]
    assert actual[:2] == old[:2] and actual[2:] != old[2:]

    # Identical nominal identity and old stage data cannot choose the
    # source of an addressed invocation from the alternate discharge.
    stale = replace(first, discharge=changed.discharge, stages=changed.stages)
    stage, observed = stale.check_ranked_weighted_observation(
        algebra, observation="addressed-trace"
    )
    assert stage == "reference" and observed.to_data() == reference.to_data()


def test_query_uses_its_own_bounds_and_arithmetic_hypotheses():
    plan, algebra = _fixture()
    with pytest.raises(FiniteLawLimit, match="bound of 5 state cells, exceeding 4"):
        plan.check_ranked_weighted_observation(
            algebra, observation="finite-answer", max_weighted_state_cells=4
        )
    _, native = plan.check_ranked_weighted_observation(
        algebra, observation="addressed-trace", max_checks=1, max_weighted_state_cells=4
    )
    assert not bool(native.value)
    with pytest.raises(ExecutionFailure) as exhausted:
        plan.check_ranked_weighted_observation(
            algebra, observation="addressed-trace", fuel=1
        )
    assert exhausted.value.diagnostic.code == "qiec-run-fuel"

    wrong_unit = replace(algebra, one=algebra.zero)
    with pytest.raises(FiniteAlgebraLawError, match="identity"):
        plan.check_ranked_weighted_observation(wrong_unit, observation="finite-answer")
    _, native_without_algebra_proof = plan.check_ranked_weighted_observation(
        wrong_unit, observation="addressed-trace"
    )
    assert native_without_algebra_proof.to_data() == native.to_data()


def test_finite_answer_can_request_the_formal_dual_coefficients():
    plan, lifted, names = _plan(_dual_source(), (False, False), (True, False))
    base = FiniteAlgebra(names["xor_bit"], names["both"], False, True)
    stage, answer = plan.check_ranked_weighted_observation(
        lifted, observation="finite-answer", formal_base=base
    )
    native_stage, executed = plan.check_ranked_weighted_observation(
        lifted, observation="addressed-trace"
    )
    # The first word contributes zero and the second has weight epsilon.
    assert stage == "ranked-weighted-state-tabulation" and native_stage == "reference"
    assert answer.formal_dual is not None
    assert (
        (answer.formal_dual.primal, answer.formal_dual.tangent)
        == executed.value
        == (False, True)
    )
    with pytest.raises(ValueError, match="formal dual.*finite-answer"):
        plan.check_ranked_weighted_observation(
            lifted, observation="addressed-trace", formal_base=base
        )
