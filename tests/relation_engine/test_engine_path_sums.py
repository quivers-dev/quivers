"""The engine's path sums agree with the dense and exact oracles and with the fixed-word evaluator.

Machines, weights, and observations come from the seeded generator in
`tests/oracles/relation_random.py`. Each case is evaluated by the plan
evaluator with every closure solver, per component and over the whole
plan, by the wavefront where it applies (single and batched), and by the
fixed-word evaluator, and compared with the dense oracle. Small consuming
machines are also checked against path enumeration, and cyclic ones
against the exact rational solve. Seeds, sizes, and tolerances are pinned
here; a failing case prints its machine as QVR source.
"""

from __future__ import annotations

from fractions import Fraction
from math import log

import numpy as np
import pytest
import torch

from quivers.core.algebras import LOG_PROB
from quivers.core.relations.engine import (
    LOG,
    REAL,
    ClosureOptions,
    Leaf,
    Limits,
    NumpyBackend,
    PlanEvaluator,
)
from quivers.core.relations.engine.lattice import wavefront
from quivers.core.relations.paths import _PathWalks
from tests.oracles.relation_dense import dense_summary, exact_total
from tests.oracles.relation_paths import Oracle, summarize
from tests.oracles.relation_random import case
from tests.relation_engine.helpers import erased, prepared

FAST_SEEDS = range(300)
"""Pinned seeds of the fast tier."""

RELATIVE = 1e-9
"""Relative tolerance of a float64 path sum against the dense oracle."""

SOLVERS = (
    ClosureOptions(),
    ClosureOptions(solver="dense"),
    ClosureOptions(solver="iterative", tolerance=1e-14),
    ClosureOptions(solver="iterative", tolerance=1e-14, implicit=False),
    ClosureOptions(per_component=False),
    ClosureOptions(exact_order=1, tolerance=1e-14),
)


def _close(actual: float, expected: float, relative: float, label: str) -> None:
    assert actual == pytest.approx(expected, rel=relative, abs=1e-300), label


@pytest.mark.parametrize("seed", FAST_SEEDS)
def test_plan_and_wavefront_path_sums_match_the_dense_oracle(seed):
    generated = case(seed)
    reproducer = generated.source()
    expected, _ = dense_summary(
        generated.relation, generated.observed, generated.values
    )
    machine = prepared(generated)
    plan = NumpyBackend().compile_plan(
        (machine.leaf,),
        Leaf(index=0),
        generated.observed,
        Limits(max_states=None, max_work=None),
    )
    for options in SOLVERS:
        iterative = options.solver == "iterative" or options.exact_order == 1
        tolerance = 1e-8 if iterative else RELATIVE
        evaluator = PlanEvaluator(plan, machine.tables, None, options)
        log_total = evaluator.forward(machine.log_slots, LOG)
        real_total = evaluator.forward(machine.log_slots.exp(), REAL)
        if expected == 0:
            assert float(log_total) == -np.inf and float(real_total) == 0, reproducer
            continue
        _close(float(log_total), log(expected), tolerance, reproducer)
        _close(float(real_total), expected, tolerance, reproducer)
    lattice = machine.lattice(generated.observed)
    if lattice is not None:
        words = tuple(word for word in generated.observed if word is not None)
        single = wavefront(lattice, machine.log_slots, (words,))
        if expected == 0:
            assert float(single[0]) == -np.inf, reproducer
        else:
            _close(float(single[0]), log(expected), RELATIVE, reproducer)


@pytest.mark.parametrize("seed", FAST_SEEDS)
def test_the_fixed_word_evaluator_matches_the_dense_oracle(seed):
    generated = case(seed)
    expected, _ = dense_summary(
        generated.relation, generated.observed, generated.values
    )
    machine = prepared(generated)
    topology = erased(machine.topology, generated.observed)
    walks = _PathWalks(
        topology,
        tuple(() if word is None else word for word in generated.observed),
        None,
        None,
        64,
    )
    total = walks._forward.evaluate(machine.log_slots, LOG_PROB)[0]
    if expected == 0:
        assert float(total) == -np.inf
    else:
        _close(float(total), log(expected), RELATIVE, generated.source())


@pytest.mark.parametrize("seed", range(120))
def test_the_dense_oracle_matches_path_enumeration_on_consuming_machines(seed):
    generated = case(seed, consuming=True, max_states=3, max_tapes=2)
    # Finite enumeration needs a word on every tape. Fix each missing word
    # to the empty word for both oracles.
    words = tuple(() if word is None else word for word in generated.observed)
    expected, _ = dense_summary(generated.relation, words, generated.values)
    paths = Oracle().paths(generated.relation, words)
    if not paths:
        assert expected == 0
        return
    total = summarize(paths, generated.values).total
    assert total == pytest.approx(expected, rel=1e-12), generated.source()


@pytest.mark.parametrize("seed", range(40))
def test_the_dense_oracle_matches_the_exact_rational_solve(seed):
    generated = case(seed, max_states=3, max_tapes=2)
    exact_values = {
        name: Fraction(value).limit_denominator(1000)
        for name, value in generated.values.items()
    }
    floats = {name: float(value) for name, value in exact_values.items()}
    expected, _ = dense_summary(generated.relation, generated.observed, floats)
    exact = exact_total(generated.relation, generated.observed, exact_values)
    assert float(exact) == pytest.approx(expected, rel=1e-12), generated.source()


@pytest.mark.parametrize("seed", range(60))
def test_batched_wavefront_matches_single_items_under_permutation_and_padding(seed):
    generated = case(seed, max_tapes=2)
    machine = prepared(generated)
    observed = tuple(
        tape for tape, word in enumerate(generated.observed) if word is not None
    )
    pattern = tuple(None if word is None else word for word in generated.observed)
    lattice = machine.lattice(pattern)
    if lattice is None:
        pytest.skip("more than two observed tapes")
    rng = np.random.default_rng(seed)
    items = []
    for _ in range(5):
        items.append(
            tuple(
                tuple(
                    int(s)
                    for s in rng.integers(
                        0,
                        generated.relation.alphabets[tape],
                        int(rng.integers(0, 5)),
                    )
                )
                for tape in observed
            )
        )
    singles = [
        float(wavefront(lattice, machine.log_slots, (item,))[0]) for item in items
    ]
    batched = wavefront(lattice, machine.log_slots, tuple(items)).tolist()
    permutation = rng.permutation(len(items))
    permuted = wavefront(
        lattice, machine.log_slots, tuple(items[i] for i in permutation)
    ).tolist()
    # one long item pads every other item further
    longest = tuple(tuple([0] * 7) for _ in observed)
    padded = wavefront(lattice, machine.log_slots, (*items, longest)).tolist()[:-1]
    for index, value in enumerate(singles):
        for other in (
            batched[index],
            permuted[list(permutation).index(index)],
            padded[index],
        ):
            if value == -np.inf:
                assert other == -np.inf
            else:
                assert other == pytest.approx(value, rel=1e-12), generated.source()


@pytest.mark.parametrize("seed", range(60))
def test_a_slot_row_per_item_is_each_items_own_wavefront(seed):
    # with one row of slots per item, item i reads only row i: its total is
    # its single total at that row, and one backward pass of the sum leaves
    # in row i the gradient of item i alone
    generated = case(seed, max_tapes=2)
    machine = prepared(generated)
    observed = tuple(
        tape for tape, word in enumerate(generated.observed) if word is not None
    )
    lattice = machine.lattice(generated.observed)
    if lattice is None:
        pytest.skip("more than two observed tapes")
    rng = np.random.default_rng(seed)
    items = tuple(
        tuple(
            tuple(
                int(s)
                for s in rng.integers(
                    0, generated.relation.alphabets[tape], int(rng.integers(0, 5))
                )
            )
            for tape in observed
        )
        for _ in range(5)
    )
    shared = machine.log_slots.detach()
    # each row its own weights, so a row read by the wrong item shows
    rows = (
        shared.unsqueeze(0)
        + torch.as_tensor(rng.uniform(-0.3, 0.0, (len(items), len(shared))))
    ).requires_grad_(True)
    totals = wavefront(lattice, rows, items)
    finite = torch.isfinite(totals)
    (gradient,) = torch.autograd.grad(
        torch.where(finite, totals, 0.0).sum(), rows, allow_unused=True
    )
    for index, item in enumerate(items):
        single_slots = rows[index].detach().clone().requires_grad_(True)
        single = wavefront(lattice, single_slots, (item,))[0]
        if not bool(torch.isfinite(single)):
            assert not bool(finite[index])
            continue
        assert float(totals[index]) == pytest.approx(float(single), rel=1e-12)
        if not single.requires_grad:
            continue
        (expected,) = torch.autograd.grad(single, single_slots, allow_unused=True)
        if expected is None:
            continue
        assert gradient is not None
        np.testing.assert_allclose(
            gradient[index].numpy(), expected.numpy(), rtol=1e-10, atol=1e-12
        )


@pytest.mark.parametrize("seed", range(60))
def test_expected_arc_traversals_match_the_dense_oracle(seed):
    generated = case(seed)
    expected_total, expected = dense_summary(
        generated.relation, generated.observed, generated.values
    )
    machine = prepared(generated)
    plan = NumpyBackend().compile_plan(
        (machine.leaf,),
        Leaf(index=0),
        generated.observed,
        Limits(max_states=None, max_work=None),
    )
    evaluator = PlanEvaluator(plan, machine.tables, None)
    if expected_total == 0:
        with pytest.raises(ValueError, match="no accepting path of positive weight"):
            evaluator.expected_traversals(machine.log_slots, False)
        return
    arcs, _, _ = evaluator.expected_traversals(machine.log_slots, False)
    counts = np.zeros(len(generated.relation.arcs))
    origin = evaluator.arc_origin
    for value, arc in zip(arcs.tolist(), origin.tolist(), strict=True):
        if arc >= 0:
            counts[machine.arc_order[arc]] += value
    np.testing.assert_allclose(counts, expected, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("seed", range(25))
def test_plan_and_wavefront_derivatives_pass_gradcheck(seed):
    generated = case(seed, max_tapes=2, max_states=3)
    machine = prepared(generated)
    expected, _ = dense_summary(
        generated.relation, generated.observed, generated.values
    )

    def objective(log_total: torch.Tensor) -> torch.Tensor:
        # At zero mass, finite differences of the log mass subtract two
        # infinities. Check the derivative of the mass itself in that case.
        if expected == 0:
            assert torch.isneginf(log_total).all()
            return log_total.exp()
        return log_total

    plan = NumpyBackend().compile_plan(
        (machine.leaf,),
        Leaf(index=0),
        generated.observed,
        Limits(max_states=None, max_work=None),
    )
    evaluator = PlanEvaluator(plan, machine.tables, None)
    theta = machine.log_slots.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda t: objective(evaluator.forward(t, LOG)), (theta,)
    )
    sparse = PlanEvaluator(
        plan, machine.tables, None, ClosureOptions(exact_order=1, tolerance=1e-15)
    )
    assert torch.autograd.gradcheck(
        lambda t: objective(sparse.forward(t, LOG)), (theta,), atol=1e-6
    )
    lattice = machine.lattice(generated.observed)
    if lattice is not None:
        words = tuple(word for word in generated.observed if word is not None)
        assert torch.autograd.gradcheck(
            lambda t: objective(wavefront(lattice, t, (words,))), (theta,)
        )


def test_wavefront_steps_and_plan_states_grow_linearly():
    generated = case(7, max_tapes=2)
    machine = prepared(generated)
    sizes = []
    for length in (10, 20, 40):
        words = tuple(
            None if word is None else tuple([0] * length) for word in generated.observed
        )
        plan = NumpyBackend().compile_plan(
            (machine.leaf,),
            Leaf(index=0),
            words,
            Limits(max_states=None, max_work=None),
        )
        sizes.append(plan.visited_states)
    observed = sum(word is not None for word in generated.observed)
    states = machine.leaf.num_states
    for length, size in zip((10, 20, 40), sizes, strict=True):
        assert size <= states * (length + 1) ** observed


@pytest.mark.parametrize("seed", range(40))
def test_closure_derivatives_agree_across_solvers(seed):
    generated = case(seed, max_tapes=2, max_states=4)
    # every tape unobserved makes every arc a closure arc
    observed = tuple(None for _ in generated.observed)
    machine = prepared(generated)
    plan = NumpyBackend().compile_plan(
        (machine.leaf,), Leaf(index=0), observed, Limits(max_states=None, max_work=None)
    )
    derivatives = []
    for options in SOLVERS:
        evaluator = PlanEvaluator(plan, machine.tables, None, options)
        theta = machine.log_slots.clone().requires_grad_(True)
        total = evaluator.forward(theta, LOG)
        assert total.requires_grad == bool(plan.machine.num_arcs), generated.source()
        if not total.requires_grad:
            return
        (gradient,) = torch.autograd.grad(total, theta)
        derivatives.append(gradient)
    for gradient in derivatives[1:]:
        torch.testing.assert_close(gradient, derivatives[0], rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("seed", range(20))
def test_arc_traversals_carry_derivatives_that_match_central_differences(seed):
    from quivers.core.relations.switches import EngineOptions
    from quivers.core.relations.engine.queries import ObservationQuery

    generated = case(seed, max_tapes=2, max_states=3)
    expected, _ = dense_summary(
        generated.relation, generated.observed, generated.values
    )
    machine = prepared(generated)
    query = ObservationQuery(
        machine.leaf,
        machine.tables,
        tuple(
            machine.topology.tapes[t].alphabet.cardinality
            for t in range(len(generated.observed))
        ),
        generated.observed,
        None,
        None,
        None,
        EngineOptions(),
    )
    arcs = len(generated.relation.arcs)
    theta = machine.log_slots.clone().requires_grad_(True)
    if expected == 0:
        with pytest.raises(ValueError, match="no accepting path of positive weight"):
            query.arc_traversals(theta, arcs, create_graph=True)
        return
    counts = query.arc_traversals(theta, arcs, create_graph=True)
    assert counts.requires_grad
    weights = torch.linspace(0.5, 1.5, arcs, dtype=torch.float64)
    (gradient,) = torch.autograd.grad((counts * weights).sum(), theta)
    step = 1e-6
    for slot in range(len(theta)):
        shift = torch.zeros_like(theta)
        shift[slot] = step
        upper = (query.arc_traversals(machine.log_slots + shift, arcs) * weights).sum()
        lower = (query.arc_traversals(machine.log_slots - shift, arcs) * weights).sum()
        assert float(gradient[slot]) == pytest.approx(
            float((upper - lower) / (2 * step)), rel=1e-5, abs=1e-7
        ), generated.source()
