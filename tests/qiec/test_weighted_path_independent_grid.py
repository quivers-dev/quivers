"""Compare the checked right actions to explicit weighted walks."""

from decimal import Decimal, localcontext
from fractions import Fraction
from math import prod
from random import Random

import pytest
import torch

from quivers.core.algebras import MARKOV
from quivers.qiec import (
    FixedRelationCostRequest,
    FixedRelationRuntimeProvider,
    ParameterId,
)
from tests.qiec.test_relation_runtime import _ambiguous_request


def _mass(word, weights, direction):
    product = prod(weights[slot] for slot in word)
    tangent = sum(
        direction[slot] * prod(weights[other] for j, other in enumerate(word) if i != j)
        for i, slot in enumerate(word)
    )
    return product, tangent


def _walks(edges):
    def search(state):
        if state == 5:
            yield (), Fraction()
        for left, right, slot, cost in edges:
            if left == state:
                for slots, tail in search(right):
                    yield (slot, *slots), cost + tail

    yield from search(0)


def _oracle(walks, weights, direction):
    atoms = [
        (*_mass((0, *slots, 1), weights, direction), cost + Fraction(1, 2))
        for slots, cost in walks
    ]
    partition = sum(p for p, _, _ in atoms)
    delta = sum(d for _, d, _ in atoms)
    numerator = sum(p * c for p, _, c in atoms)
    numerator_delta = sum(d * c for _, d, c in atoms)
    cost_mean = numerator / partition
    cost_action = (numerator_delta - cost_mean * delta) / partition
    with localcontext() as arithmetic:
        arithmetic.prec = 60

        def dec(value):
            return Decimal(value.numerator) / Decimal(value.denominator)

        logarithmic_mass = sum(dec(p) * dec(p).ln() for p, _, _ in atoms if p)
        entropy = dec(partition).ln() - logarithmic_mass / dec(partition)
        entropy_action = None
        if not any(not p and d > 0 for p, d, _ in atoms):
            change = sum(dec(d) * (1 + dec(p).ln()) for p, d, _ in atoms if p)
            entropy_action = (
                dec(delta) / dec(partition)
                - change / dec(partition)
                + logarithmic_mass * dec(delta) / dec(partition) ** 2
            )
    return cost_mean, cost_action, entropy, entropy_action


def test_explicit_weighted_walks():
    original, _, _ = _ambiguous_request(MARKOV)
    ids = tuple(
        ParameterId.derive("independent-weighted-grid", slot) for slot in range(5)
    )
    rng = Random(38470)
    checked = set()
    for sample in range(32):
        weights = (
            Fraction(1, 2),
            Fraction(1, 4),
            Fraction(1, 8),
            Fraction(0),
            Fraction(0) if sample % 2 else Fraction(1, 4),
        )
        direction = tuple(
            Fraction(rng.randrange(-3 if weight else 0, 4), 16) for weight in weights
        )
        edges = [(i, i + 1, 2, Fraction(i - 2, 4)) for i in range(5)]
        for left in range(5):
            for right in range(left + 1, 6):
                if rng.random() < 0.6:
                    edges.append(
                        (
                            left,
                            right,
                            rng.randrange(5),
                            Fraction(rng.randrange(-7, 8), 4),
                        )
                    )
        relation = original.relation.with_(
            n_states=6,
            arcs=tuple(
                (left, right, (None, None), slot) for left, right, slot, _ in edges
            ),
            initial=((0, 0),),
            final=((5, 1),),
            weight_names=tuple(f"w{i}" for i in range(5)),
            weight_parameters=ids,
        )
        parameters = {
            parameter: torch.tensor(float(weight), dtype=torch.float64)
            for parameter, weight in zip(ids, weights, strict=True)
        }
        step = dict(zip(ids, map(float, direction), strict=True))
        costs = FixedRelationCostRequest(
            relation=relation,
            words=((), ()),
            max_states=1000,
            max_work=100_000,
            initial_costs=(1.0,),
            final_costs=(-0.5,),
            arc_costs=tuple(float(cost) for _, _, _, cost in edges),
        )
        entropy = original.with_(
            relation=relation,
            operation="path_entropy",
            words=((), ()),
            max_states=1000,
            max_work=100_000,
        )
        actual_cost = FixedRelationRuntimeProvider(
            costs, parameters, handler_name="grid"
        ).path_statistic_right_action(step)
        actual_entropy = FixedRelationRuntimeProvider(
            entropy, parameters, handler_name="grid"
        ).path_statistic_right_action(step)
        cost_mean, cost_action, value, action = _oracle(
            _walks(edges), weights, direction
        )
        assert float(actual_cost.value) == float(cost_mean)
        assert float(actual_cost.tangent) == pytest.approx(
            float(cost_action), abs=2e-10
        )
        assert float(actual_entropy.value) == pytest.approx(float(value), abs=2e-12)
        checked.add(action is None)
        if action is None:
            assert actual_entropy.tangent is None
            assert actual_entropy.missing == "entropy support opens at first order"
        else:
            assert actual_entropy.missing is None
            assert float(actual_entropy.tangent) == pytest.approx(
                float(action), abs=2e-10
            )
    assert checked == {True, False}
