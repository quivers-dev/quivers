"""Repeated authored minimum-risk refits against an independent path oracle."""

from fractions import Fraction
from hashlib import sha256

import pytest
import torch

from quivers.core.relations import FixedStringQuery, QueryWork
from quivers.dsl import Compiler, module_to_source, parse
from quivers.qiec import (
    REAL,
    FixedRelationCostRequest,
    FixedRelationRequest,
    FixedRelationRuntimeProvider,
    ParameterId,
    QiecModule,
    RelationWeightComplement,
    RuntimeConfiguration,
    dumps,
    loads,
    run_named,
)

_MODULE = "authored_minimum_risk"
_SOURCE = """object Letters : FinSet 2

relation aligner [algebra=markov, states=5]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, eps), weight=shared]
    arc 0 -> 1 [labels=(0, eps), weight=shared]
    arc 1 -> 3 [labels=(eps, 1), weight=shared]
    arc 0 -> 2 [labels=(eps, 1), weight=other]
    arc 2 -> 4 [labels=(0, eps), weight=one]
    arc 0 -> 3 [labels=(0, 0), weight=shared]
    final 3 [weight=one]
    final 4 [weight=one]

relation_score risk : Real [operation=expected_path_cost, relation=aligner]
relation_score pair : Real [operation=pair_weight, relation=aligner]
"""
_RATE = Fraction(1, 64)
_STEPS = 8


def _fixture():
    compiler = Compiler(parse(module_to_source(parse(_SOURCE))), module_name=_MODULE)
    spec = compiler.relation_specs["aligner"]
    observation = dict(relation=spec, words=((0,), (1,)), max_states=5, max_work=6)
    risk = FixedRelationCostRequest(
        **observation,
        initial_costs=(0.25,),
        arc_costs=(1.5, -0.5, 1.0, -0.75, -0.25, 100.0),
        final_costs=(0.25, -0.25),
    )
    pair = FixedRelationRequest(**observation, operation="pair_weight")
    risk_wire = dumps(risk)
    pair_wire = dumps(pair)
    assert sha256(risk_wire.encode()).hexdigest() == (
        "209c82e46ca6e4b739c9ab194422ade6ca40a8348df6782c8f0bcf2afa2cefd4"
    )
    assert sha256(pair_wire.encode()).hexdigest() == (
        "efd14e8473a912c6f6cf4f45af9411904ca2a51470381910dc766f8e40177471"
    )
    decoded_risk, decoded_pair = loads(risk_wire), loads(pair_wire)
    assert isinstance(decoded_risk, FixedRelationCostRequest)
    assert isinstance(decoded_pair, FixedRelationRequest)
    assert dumps(decoded_risk) == risk_wire and dumps(decoded_pair) == pair_wire
    module = loads(dumps(compiler.qiec_module))
    assert isinstance(module, QiecModule)
    assert {item.name: item.id.digest for item in module.handlers} == {
        "__relation_score_risk": (
            "1a295fb3291c30ce2a5b49f3462c789c0161ca9cf7352f49ee5670c5eb6fab18"
        ),
        "__relation_score_pair": (
            "16d122031c129c4920b36721119900120cecfea5b57eb1df7019b547d9913bd5"
        ),
    }

    owner = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    one_id, shared_id, other_id = (
        ParameterId.derive(_MODULE, "relation_weights", name)
        for name in ("one", "shared", "other")
    )
    parameters = {
        one_id: owner.new_ones(()),
        shared_id: owner,
        other_id: RelationWeightComplement(owner=shared_id),
    }
    runtime = RuntimeConfiguration(
        providers=(
            FixedRelationRuntimeProvider.for_score("risk", decoded_risk, parameters),
            FixedRelationRuntimeProvider.for_score("pair", decoded_pair, parameters),
        )
    )
    return module, runtime, owner


def _score(module, runtime, name):
    result = run_named(module, name, runtime=runtime)
    assert result.result_type == REAL and isinstance(result.value, torch.Tensor)
    assert result.value.requires_grad
    return result.value


def _enumerate(parameter: float):
    # Independent complete list of accepting walks for (0, 1). Each row is
    # the exact evaluated path mass, its derivative, and its total cost.
    # The two parallel routes use the shared slot twice. The third route
    # uses its live complement. The costly (0, 0) route cannot contribute.
    p = Fraction(parameter)
    other = Fraction(1.0 - parameter)
    paths = ((p * p, 2 * p, 3), (p * p, 2 * p, 1), (other, -1, -1))
    normalizer = sum(mass for mass, _, _ in paths)
    d_normalizer = sum(derivative for _, derivative, _ in paths)
    numerator = sum(mass * cost for mass, _, cost in paths)
    d_numerator = sum(derivative * cost for _, derivative, cost in paths)
    risk = numerator / normalizer
    gradient = (d_numerator - risk * d_normalizer) / normalizer
    likelihood_gradient = -d_normalizer / normalizer
    return risk, gradient, likelihood_gradient


def test_repeated_authored_minimum_risk_updates_match_all_accepting_paths(monkeypatch):
    module, runtime, owner = _fixture()
    used = []
    statistics = FixedStringQuery.path_statistics

    def observe(query, **costs):
        result = statistics(query, **costs)
        used.append((query, query._walks, query.work))
        return result

    monkeypatch.setattr(FixedStringQuery, "path_statistics", observe)
    optimizer = torch.optim.SGD((owner,), lr=float(_RATE))
    previous_risk = float("inf")
    reference_parameter = Fraction(1, 2)
    for _ in range(_STEPS):
        optimizer.zero_grad(set_to_none=True)
        before = owner.item()
        expected_risk, expected_gradient, _ = _enumerate(before)
        loss = _score(module, runtime, "risk")
        assert loss.item() == pytest.approx(float(expected_risk), abs=5e-15)
        assert loss.item() < previous_risk
        previous_risk = loss.item()
        loss.backward()
        assert owner.grad is not None
        assert owner.grad.item() == pytest.approx(float(expected_gradient), abs=2e-14)
        optimizer.step()

        step = Fraction(before) - _RATE * expected_gradient
        assert owner.item() == pytest.approx(float(step), abs=5e-15)
        independent_gradient = _enumerate(float(reference_parameter))[1]
        reference_parameter = Fraction(
            float(reference_parameter - _RATE * independent_gradient)
        )
        assert owner.item() == pytest.approx(float(reference_parameter), abs=5e-15)
        assert 0 < owner.item() < before

    final = _score(module, runtime, "risk")
    assert final.item() == pytest.approx(float(_enumerate(owner.item())[0]), abs=5e-15)
    assert final.item() < previous_risk
    assert len(used) == _STEPS + 1
    query, chart, work = used[0]
    assert all(
        seen_query is query and seen_chart is chart and seen_work == work
        for seen_query, seen_chart, seen_work in used
    )
    assert work == QueryWork(
        visited_states=5, candidate_arcs=6, active_states=5, active_arcs=5
    )


def test_pair_likelihood_changes_the_first_update_in_the_wrong_direction():
    module, runtime, owner = _fixture()
    risk, risk_gradient, pair_gradient = _enumerate(owner.item())
    checked_risk = _score(module, runtime, "risk")
    assert checked_risk.item() == float(risk)
    assert risk_gradient > 0 > pair_gradient
    before = owner.item()
    optimizer = torch.optim.SGD((owner,), lr=float(_RATE))
    wrong = -_score(module, runtime, "pair").log()
    wrong.backward()
    assert owner.grad is not None and owner.grad.item() == float(pair_gradient)
    optimizer.step()
    assert owner.item() == float(Fraction(before) - _RATE * pair_gradient)
    assert owner.item() > before > float(Fraction(before) - _RATE * risk_gradient)
