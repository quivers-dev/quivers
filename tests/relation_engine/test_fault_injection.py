"""Every known fault of the engine is caught by the correctness regime.

Each fault is injected in turn and the engine's differential tests are run
over pinned seeds; at least one must fail. A fault that no test catches is
a missing test. With no fault injected, the same checks pass.
"""

from __future__ import annotations

import pytest

from quivers.core.relations.engine._faults import FAULTS, injected
from tests.relation_engine import test_engine_path_sums as regime
from quivers.core.relations.switches import engine_options
from tests.relation_engine import test_batch as batches
from tests.relation_engine import test_lazy_recipes as recipes


def _reference_recipes(seed: int) -> None:
    # the faults are injected into the reference compiler and evaluator, so
    # the recipe check runs on them even when ArcWeight is installed
    with engine_options(backend="numpy", kernel="torch"):
        recipes.test_lazy_recipe_plans_match_the_dense_oracle(seed)


def _batched(seed: int) -> None:
    # counts of a batch against its single queries, on a few pinned cases
    if seed >= 4:
        pytest.skip("four pinned batch cases")
    algebra = ("markov", "logprob")[seed % 2]
    relation = ("edit", "twice")[seed // 2]
    batches._compare(algebra, relation, "expected_counts", [0, 2, 3])


SEEDS = range(80)
"""The pinned seeds each fault is checked against."""

CHECKS = (
    regime.test_plan_and_wavefront_path_sums_match_the_dense_oracle,
    regime.test_batched_wavefront_matches_single_items_under_permutation_and_padding,
    regime.test_expected_arc_traversals_match_the_dense_oracle,
    regime.test_closure_derivatives_agree_across_solvers,
    _reference_recipes,
    _batched,
)


def _failures() -> int:
    caught = 0
    try:
        batches.test_item_gradients_keep_the_observation_order()
    except AssertionError:
        caught += 1
    for check in CHECKS:
        for seed in SEEDS:
            try:
                check(seed)
            except AssertionError, ValueError, RuntimeError:
                caught += 1
            except pytest.skip.Exception:
                pass
    for seed in range(12):
        try:
            regime.test_plan_and_wavefront_derivatives_pass_gradcheck(seed)
        except AssertionError, ValueError, RuntimeError:
            caught += 1
        except pytest.skip.Exception:
            pass
    return caught


def test_the_regime_passes_without_a_fault():
    assert _failures() == 0


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_every_fault_is_caught(fault):
    with injected(fault):
        assert _failures() > 0, f"no test catches the fault {fault!r}"
