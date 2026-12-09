"""The ArcWeight backend compiles the same plans as the NumPy reference.

ArcWeight is an optional dependency until its 0.4 release is published;
these tests run wherever it is importable and are reported as skipped
with that reason elsewhere.
"""

from __future__ import annotations

import numpy as np
import pytest

from quivers.core.relations.engine import (
    LOG,
    REAL,
    Leaf,
    Limits,
    NumpyBackend,
    PlanEvaluator,
)
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from tests.oracles.relation_dense import dense_summary
from tests.oracles.relation_random import case
from tests.relation_engine.helpers import prepared

pytestmark = pytest.mark.skipif(
    arcweight_module() is None, reason="the optional arcweight package is not installed"
)

SEEDS = range(300)


@pytest.mark.parametrize("seed", SEEDS)
def test_arcweight_and_reference_plans_agree(seed):
    from quivers.core.relations.engine.arcweight_backend import ArcWeightBackend

    generated = case(seed)
    machine = prepared(generated)
    limits = Limits(max_states=None, max_work=None)
    reference = NumpyBackend().compile_plan(
        (machine.leaf,), Leaf(index=0), generated.observed, limits
    )
    candidate = ArcWeightBackend().compile_plan(
        (machine.leaf,), Leaf(index=0), generated.observed, limits
    )
    assert candidate.machine.num_states == reference.machine.num_states
    assert candidate.machine.num_arcs == reference.machine.num_arcs
    assert candidate.visited_states == reference.visited_states
    assert candidate.examined_arcs == reference.examined_arcs
    assert np.array_equal(
        np.sort(candidate.component_cyclic), np.sort(reference.component_cyclic)
    )
    expected, _ = dense_summary(
        generated.relation, generated.observed, generated.values
    )
    for plan in (reference, candidate):
        evaluator = PlanEvaluator(plan, machine.tables, None)
        total = float(evaluator.forward(machine.log_slots.exp(), REAL))
        assert total == pytest.approx(expected, rel=1e-9, abs=1e-300), (
            generated.source()
        )
        log_total = float(evaluator.forward(machine.log_slots, LOG))
        assert log_total == pytest.approx(
            np.log(expected) if expected else -np.inf, rel=1e-9
        )


@pytest.mark.parametrize("seed", range(200))
def test_arcweight_recipe_plans_match_the_dense_oracle(seed):
    from tests.relation_engine import test_lazy_recipes as recipes
    from quivers.core.relations.engine.options import engine_options

    with engine_options(backend="arcweight"):
        recipes.test_lazy_recipe_plans_match_the_dense_oracle(seed)
