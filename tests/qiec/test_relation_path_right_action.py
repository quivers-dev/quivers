"""Affine raw Markov actions use the checked fixed query's actual occurrences."""

from fractions import Fraction
from math import inf, log, nextafter

import pytest
import torch

from quivers.core.algebras import LOG_PROB, MARKOV
from quivers.core.relations import ProductiveEpsilonCycleError, RelationLimitError
from quivers.qiec import (
    CoreRuntimeProvider,
    FixedRelationCostRequest,
    FixedRelationRuntimeProvider,
    ParameterId,
    RelationWeightComplement,
    RuntimeConfiguration,
    dumps,
    loads,
    run_named,
)
from tests.qiec.test_relation_runtime import _ambiguous_request, _module


def _provider(request, parameters):
    decoded = loads(dumps(request))
    assert decoded == request
    return FixedRelationRuntimeProvider(decoded, parameters, handler_name="channel")


def _native(provider):
    runtime = RuntimeConfiguration(
        selections=(), providers=(CoreRuntimeProvider(), provider)
    )
    return run_named(_module("Real"), "evaluate", (None,), runtime=runtime).value


def _cost(observation):
    return FixedRelationCostRequest(
        relation=observation.relation,
        words=observation.words,
        max_states=observation.max_states,
        max_work=observation.max_work,
        initial_costs=(-1.0,),
        arc_costs=(-7.0, 1.0, -2.0),
        final_costs=(0.5,),
    )


def _mean(a, b):
    return -Fraction(1, 2) + (-6 * a - 2 * b) / (2 * a + b)


def test_native_cost_action_keeps_the_live_zero_and_original_ties():
    observation, parameters, (a_id, b_id, _) = _ambiguous_request(MARKOV)
    provider = _provider(_cost(observation), parameters)
    a, b = Fraction(1, 8), Fraction(1, 4)
    interior = provider.path_statistic_right_action({a_id: 1.0})
    assert float(interior.value) == pytest.approx(float(_mean(a, b)))
    # The two a occurrences have costs -7 and 1. Both vary with a.
    expected_da = -2 * b / (2 * a + b) ** 2
    assert float(interior.tangent) == pytest.approx(float(expected_da))

    h = Fraction(1, 2**30)
    with torch.no_grad():
        parameters[b_id].zero_()
    boundary = provider.path_statistic_right_action({b_id: 1.0})
    actual_native = _native(provider)
    torch.testing.assert_close(boundary.value, actual_native)
    assert float(boundary.value) == pytest.approx(float(_mean(a, 0)))
    assert float(boundary.tangent) == pytest.approx(4.0)
    nearby = (_mean(a, h) - _mean(a, 0)) / h
    assert abs(nearby - 4) < Fraction(1, 2**25)

    # The default native read still differentiates on current support.
    (supportwise,) = torch.autograd.grad(actual_native, (parameters[b_id],))
    assert float(supportwise) == 0.0
    with pytest.raises(ValueError, match="admissible affine direction"):
        provider.path_statistic_right_action({b_id: -1.0})
    with pytest.raises(ValueError, match="original parameter identities"):
        provider.path_statistic_right_action({ParameterId.derive("wrong"): 1.0})


def test_entropy_reports_first_order_opening_and_checks_the_finite_action():
    observation, parameters, (a_id, b_id, _) = _ambiguous_request(MARKOV)
    provider = _provider(observation.with_(operation="path_entropy"), parameters)
    interior = provider.path_statistic_right_action({a_id: 0.25, b_id: -0.125})
    assert interior.missing is None
    assert float(interior.value) == pytest.approx(1.5 * log(2))
    assert float(interior.tangent) == pytest.approx(5 / 8 * log(2))

    with torch.no_grad():
        parameters[b_id].zero_()
    now = provider.path_statistic_right_action({b_id: 1.0})
    assert now.tangent is None
    assert now.missing == "entropy support opens at first order"
    assert float(now.value) == pytest.approx(log(2))
    torch.testing.assert_close(now.value, _native(provider))

    unchanged = provider.path_statistic_right_action({a_id: 1.0})
    assert unchanged.missing is None and float(unchanged.tangent) == 0.0


def test_two_opening_factors_and_unobserved_arcs_do_not_open_entropy_at_first_order():
    observation, parameters, (a_id, b_id, unit_id) = _ambiguous_request(MARKOV)
    z = ParameterId.derive("two opening zero occurrences")
    miss = ParameterId.derive("different observed word")
    parameters[z] = torch.zeros((), dtype=torch.float64, requires_grad=False)
    parameters[miss] = torch.zeros((), dtype=torch.float64, requires_grad=False)
    relation = observation.relation.with_(
        n_states=3,
        arcs=(
            (0, 1, (0, 0), 0),
            (0, 1, (0, 0), 1),
            (0, 2, (None, None), 2),
            (2, 1, (0, 0), 2),
            (0, 1, (0, 1), 3),
        ),
        final=((1, 4),),
        initial=((0, 4),),
        weight_names=("a", "b", "twice", "unobserved", "unit"),
        weight_parameters=(a_id, b_id, z, miss, unit_id),
    )
    request = observation.with_(relation=relation, operation="path_entropy")
    provider = _provider(request, parameters)
    direction = {a_id: 1.0, z: 1.0, miss: 1.0}
    actual = provider.path_statistic_right_action(direction)
    # Before the perturbation, the two weights 1/8 and 1/4 normalize to
    # 1/3 and 2/3. The only extra observed path gains mass t**2.
    assert float(actual.value) == pytest.approx(log(3) - 2 / 3 * log(2))
    assert actual.missing is None
    assert float(actual.tangent) == pytest.approx(16 / 9 * log(2))
    torch.testing.assert_close(actual.value, _native(provider))

    # Same value at the base point, but the zero arc is now directly observed.
    changed_arc = (0, 1, (0, 0), 3)
    changed = request.with_(
        relation=relation.with_(arcs=(*relation.arcs[:-1], changed_arc))
    )
    wrong = _provider(changed, parameters).path_statistic_right_action(direction)
    torch.testing.assert_close(actual.value, wrong.value)
    assert (
        wrong.tangent is None
        and wrong.missing == "entropy support opens at first order"
    )


@pytest.mark.parametrize("boundary", ["initial", "final"])
def test_entropy_distinguishes_an_opening_boundary_mark(boundary):
    observation, parameters, (a_id, b_id, _) = _ambiguous_request(MARKOV)
    with torch.no_grad():
        parameters[b_id].zero_()
    source, target = (2, 1) if boundary == "initial" else (0, 2)
    relation = observation.relation
    mark = (*getattr(relation, boundary), (2, 2))
    relation = relation.with_(
        n_states=3,
        arcs=(*relation.arcs, (source, target, (0, 0), 3)),
        **{boundary: mark},
    )
    request = observation.with_(relation=relation, operation="path_entropy")
    value = _provider(request, parameters).path_statistic_right_action({b_id: 1.0})
    assert value.missing == "entropy support opens at first order"
    assert value.tangent is None
    assert float(value.value) == pytest.approx(log(2))


def test_path_action_distinguishes_cycle_representation_and_zero_mass_limits():
    observation, parameters, (a_id, b_id, _) = _ambiguous_request(MARKOV)
    relation = observation.relation
    changed = relation.with_(arcs=(*relation.arcs, (0, 0, (None, None), 0)))
    cyclic = observation.with_(
        relation=changed, operation="path_entropy", max_closure_size=2
    )
    provider = _provider(cyclic, parameters)
    assert bool(torch.isfinite(_native(provider)))
    with pytest.raises(
        ProductiveEpsilonCycleError, match="acyclic productive observation"
    ):
        provider.path_statistic_right_action({a_id: 1.0})

    cost_provider = _provider(_cost(observation), parameters)
    with torch.no_grad():
        parameters[a_id].fill_(1e-320)
        parameters[b_id].zero_()
    with pytest.raises(FloatingPointError, match="represented in linear float64"):
        cost_provider.path_statistic_right_action({b_id: 1.0})
    entropy_provider = _provider(
        observation.with_(operation="path_entropy"), parameters
    )
    with torch.no_grad():
        parameters[b_id].fill_(2e-320)
    with pytest.raises(FloatingPointError, match="entropy right action.*float64"):
        entropy_provider.path_statistic_right_action({b_id: 1.0})
    with torch.no_grad():
        parameters[a_id].zero_()
        parameters[b_id].zero_()
    with pytest.raises(ValueError, match="positive finite normalizer"):
        cost_provider.path_statistic_right_action({b_id: 1.0})


def test_normalized_signed_cost_remains_available_below_linear_mass_range():
    observation, parameters, (a_id, b_id, _) = _ambiguous_request(MARKOV)
    tiny = 2.0**-700
    with torch.no_grad():
        parameters[a_id].fill_(tiny)
        parameters[b_id].fill_(tiny)
    relation = observation.relation.with_(
        n_states=4,
        arcs=(
            (0, 2, (None, None), 0),
            (2, 1, (0, 0), 0),
            (0, 3, (None, None), 2),
            (3, 1, (0, 0), 2),
        ),
    )
    request = _cost(observation).with_(
        relation=relation,
        initial_costs=None,
        arc_costs=(0.0, 1.0, 0.0, 2.0),
        final_costs=None,
    )
    provider = _provider(request, parameters)
    report = provider.path_statistic_right_action({a_id: tiny})
    # Both path probabilities have the common factor 2**-1400. The
    # perturbed cost is ((1+t)**2 + 2) / ((1+t)**2 + 1).
    assert tiny * tiny == 0.0
    assert float(report.value) == pytest.approx(1.5)
    assert float(report.tangent) == pytest.approx(-0.5)
    torch.testing.assert_close(report.value, _native(provider))


def test_log_and_complement_coordinates_keep_the_existing_native_contract():
    observation, parameters, (a_id, b_id, _) = _ambiguous_request(LOG_PROB)
    log_provider = _provider(observation.with_(operation="path_entropy"), parameters)
    assert bool(torch.isfinite(_native(log_provider)))
    with pytest.raises(TypeError, match="raw Markov"):
        log_provider.path_statistic_right_action({a_id: 1.0})

    observation, parameters, (_, _, _) = _ambiguous_request(MARKOV)
    parameters[b_id] = RelationWeightComplement(owner=a_id)
    complement = _provider(observation.with_(operation="path_entropy"), parameters)
    assert bool(torch.isfinite(_native(complement)))
    with pytest.raises(ValueError, match="complement coordinates"):
        complement.path_statistic_right_action({a_id: 1.0})

    with pytest.raises(ValueError, match="fixed entropy or cost request"):
        _provider(observation, parameters).path_statistic_right_action({})


def test_cost_action_distinguishes_dyadics_with_the_same_float64_log():
    observation, parameters, (a_id, b_id, _) = _ambiguous_request(MARKOV)
    with torch.no_grad():
        parameters[a_id].fill_(1)
        parameters[b_id].zero_()
    low = 2.0**500
    high = nextafter(low, inf)
    encoded = torch.tensor([low, high], dtype=torch.float64).log()
    assert low != high and encoded[0] == encoded[1]
    request = _cost(observation).with_(
        initial_costs=None, arc_costs=(high, -low, 0.0), final_costs=None
    )
    result = _provider(request, parameters).path_statistic_right_action({b_id: 1.0})
    # The two positive routes have tied unit masses and distinct opposing
    # costs. The third route opens with zero cost and adds to the denominator.
    difference = Fraction.from_float(high) - Fraction.from_float(low)
    assert float(result.value) == float(difference / 2)
    assert float(result.tangent) == float(-difference / 4)


def test_cost_action_rounds_only_the_final_value_and_direction():
    observation, parameters, (a_id, b_id, _) = _ambiguous_request(MARKOV)
    with torch.no_grad():
        parameters[a_id].fill_(1)
        parameters[b_id].fill_(1)
    minimum = nextafter(0.0, 1.0)
    request = _cost(observation).with_(
        initial_costs=None, arc_costs=(-minimum, -minimum, 0.0), final_costs=None
    )
    result = _provider(request, parameters).path_statistic_right_action({})
    # The exact mean is two thirds of the smallest subnormal, with negative sign.
    assert result.value.dtype == torch.float64
    assert result.value.device == parameters[a_id].device
    assert float(result.value) == -minimum
    assert float(result.tangent) == 0

    underflow = request.with_(arc_costs=(minimum, 0.0, 0.0))
    with pytest.raises(
        FloatingPointError, match="value.*represented in linear float64"
    ):
        _provider(underflow, parameters).path_statistic_right_action({})

    with torch.no_grad():
        parameters[b_id].zero_()
    tiny_direction = request.with_(arc_costs=(0.0, 0.0, minimum))
    with pytest.raises(
        FloatingPointError, match="tangent.*represented in linear float64"
    ):
        _provider(tiny_direction, parameters).path_statistic_right_action({b_id: 0.5})

    largest = torch.finfo(torch.float64).max
    overflow = request.with_(initial_costs=(largest,), final_costs=(largest,))
    with pytest.raises(
        FloatingPointError, match="value.*represented in linear float64"
    ):
        _provider(overflow, parameters).path_statistic_right_action({})


def test_cost_action_uses_original_marks_and_every_observed_arc_occurrence():
    observation, parameters, (a_id, b_id, unit) = _ambiguous_request(MARKOV)
    bridge = ParameterId.derive("observed cost bridge")
    parameters[bridge] = torch.tensor(0.0, dtype=torch.float64)
    with torch.no_grad():
        parameters[a_id].fill_(0.5)
        parameters[b_id].fill_(0.25)
    relation = observation.relation.with_(
        n_states=2,
        arcs=((0, 0, (0, 0), 0), (1, 1, (0, 0), 1), (0, 1, (0, 0), 2)),
        initial=((1, 3), (0, 3)),
        final=((1, 3), (0, 3)),
        weight_names=("a", "b", "bridge", "unit"),
        weight_parameters=(a_id, b_id, bridge, unit),
    )
    request = _cost(observation).with_(
        relation=relation,
        words=((0, 0), (0, 0)),
        initial_costs=(13.0, -3.0),
        arc_costs=(1.0, -4.0, 7.0),
        final_costs=(-2.0, 5.0),
    )
    actual = _provider(request, parameters).path_statistic_right_action({bridge: 1.0})
    # The four two-step paths have costs 3, 4, 3 and -2. The original
    # loop occurrence for each stay appears at both observed offsets.
    masses = (Fraction(1, 16), Fraction(1, 4), 0, 0)
    tangents = (0, 0, Fraction(1, 2), Fraction(1, 4))
    costs = (3, 4, 3, -2)
    mean = sum(m * c for m, c in zip(masses, costs, strict=True)) / sum(masses)
    action = sum(d * (c - mean) for d, c in zip(tangents, costs, strict=True)) / sum(
        masses
    )
    assert float(actual.value) == float(mean)
    assert float(actual.tangent) == float(action)


def test_cost_action_keeps_topology_limits_with_exponentially_many_paths():
    observation, parameters, (a_id, b_id, unit) = _ambiguous_request(MARKOV)
    length = 64
    relation = observation.relation.with_(
        n_states=length + 1,
        arcs=tuple(
            (step, step + 1, (None, None), slot)
            for step in range(length)
            for slot in (0, 1)
        ),
        initial=((0, 2),),
        final=((length, 2),),
        weight_names=("a", "b", "unit"),
        weight_parameters=(a_id, b_id, unit),
    )
    request = _cost(observation).with_(
        relation=relation,
        words=((), ()),
        initial_costs=None,
        final_costs=None,
        arc_costs=(0.0, 1.0) * length,
        max_states=length + 1,
        max_work=2 * length,
    )
    result = _provider(request, parameters).path_statistic_right_action({b_id: 1.0})
    # The choices at every layer are independent under the normalized path law.
    a, b = Fraction(1, 8), Fraction(1, 4)
    assert float(result.value) == float(length * b / (a + b))
    assert float(result.tangent) == float(length * a / (a + b) ** 2)
    below = request.with_(max_work=request.max_work - 1)
    with pytest.raises(RelationLimitError, match="exceeds max_work"):
        _provider(below, parameters).path_statistic_right_action({b_id: 1.0})
