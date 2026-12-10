"""Enumerative forward-KL and proximal-optimality tests on sparse languages."""

from itertools import product
from math import log

import pytest
import torch
from torch import nn

from quivers import FinSet, StringSet
from quivers.core.algebras import LOG_PROB
from quivers.core.relations import (
    Arc,
    Boundary,
    NgramFamily,
    RationalRelation,
    RelationLimitError,
    RelationTopology,
    penalized_regular_ngram_projection,
    regular_projection,
)

_TAPE = StringSet(alphabet=FinSet(name="Two", cardinality=2))
_WORDS = tuple(word for n in range(3) for word in product(range(2), repeat=n))
_FEATURES = ((0,), (0, 0), (0, 1), (1,), (1, 0), (1, 1))
_POLICY = dict(max_states=200, max_work=1200, max_iterations=2500)


def _language(first=0.0, second=0.0):
    topology = RelationTopology(
        tapes=(_TAPE,),
        input_tapes=0,
        n_states=3,
        arcs=tuple(
            Arc(source=state, target=state + 1, labels=(symbol,), weight=symbol)
            for state in range(2)
            for symbol in range(2)
        ),
        initial=(Boundary(state=0, weight=2),),
        final=tuple(Boundary(state=state, weight=2) for state in range(3)),
        weight_names=("a", "b", "unit"),
    )
    weights = nn.Parameter(torch.tensor([first, second, 0], dtype=torch.float64))
    return RationalRelation(topology, weights, algebra=LOG_PROB), weights


def _feature_rows(like):
    return like.new_tensor(
        [
            [
                sum(word[i : i + len(gram)] == gram for i in range(len(word)))
                for gram in _FEATURES
            ]
            for word in _WORDS
        ]
    )


def test_regular_proximal_fit_matches_dense_forward_kl_and_feature_expectations():
    base, base_weights = _language()
    model, _ = _language(1.2, -0.25)
    fit = penalized_regular_ngram_projection(
        base, model, _FEATURES, penalty=0.15, tolerance=3e-7, **_POLICY
    )
    assert fit.status == "converged"
    observed = torch.stack([fit.message.weight((word,)) for word in _WORDS])
    prior = torch.stack([base.weight((word,)) for word in _WORDS]).detach()
    raw_target = (
        prior + torch.stack([model.weight((word,)) for word in _WORDS]).detach()
    )
    target = raw_target.softmax(0)
    rows = _feature_rows(prior)
    oracle_scores = prior + rows @ fit.coefficients
    log_q = oracle_scores.log_softmax(0)
    log_p = raw_target.log_softmax(0)
    torch.testing.assert_close(observed, oracle_scores)
    torch.testing.assert_close(fit.log_normalizer, oracle_scores.logsumexp(0))
    torch.testing.assert_close(fit.log_tilt_mass, raw_target.logsumexp(0))
    torch.testing.assert_close(fit.target_moments, target @ rows)
    torch.testing.assert_close(fit.fitted_moments, log_q.exp() @ rows)
    torch.testing.assert_close(
        fit.objective_change,
        (target * (log_p - log_q)).sum()
        - (target * (log_p - prior.log_softmax(0))).sum()
        + fit.regularization,
    )
    dense = NgramFamily(_WORDS, 2).project_penalized(
        raw_target,
        base_log_weights=prior,
        penalty=0.15,
        tolerance=3e-7,
        max_iterations=2500,
    )
    assert dense.status == "converged"
    torch.testing.assert_close(dense.log_probabilities, log_q, atol=1e-5, rtol=1e-5)
    assert 0 < len(fit.active_features) < len(_FEATURES)
    assert fit.retained_states < fit.full_candidate_states
    with torch.no_grad():
        base_weights[0] += 100
    torch.testing.assert_close(fit.message.weight(((0, 0),)), observed[-4])


def test_fixed_step_matches_global_covariance_bound_and_counts_moment_evaluations():
    base, weights = _language()
    model, _ = _language(1.2, -0.25)
    rows = _feature_rows(weights)
    target_scores = weights.new_tensor(
        [sum((1.2, -0.25)[symbol] for symbol in word) for word in _WORDS]
    )
    tilt = target_scores.softmax(0)
    direction = tilt @ rows - rows.mean(0)
    # The two unigram count ranges are 2 and the four bigram ranges are
    # 1. The global denominator is (2 * 4 + 4) / 4 = 3.
    fixed = penalized_regular_ngram_projection(
        base,
        model,
        _FEATURES,
        penalty=0.0,
        tolerance=1e-10,
        optimizer="fixed_lipschitz",
        **(_POLICY | dict(max_iterations=1)),
    )
    assert fixed.optimizer == "fixed_lipschitz" and fixed.status == "limit"
    assert fixed.iterations == 1 and fixed.moment_evaluations == 3
    torch.testing.assert_close(fixed.coefficients, direction / 3)
    torch.testing.assert_close(fixed.target_moments, tilt @ rows)
    torch.testing.assert_close(
        fixed.fitted_moments, (rows @ (direction / 3)).softmax(0) @ rows
    )

    unigram_rows = rows[:, (0, 3)]
    for optimizer in ("backtracking", "fixed_lipschitz"):
        fit = penalized_regular_ngram_projection(
            base,
            model,
            _FEATURES[::3],
            penalty=0.0,
            tolerance=1e-9,
            optimizer=optimizer,
            **_POLICY,
        )
        assert fit.status == "converged" and fit.optimizer == optimizer
        assert fit.moment_evaluations >= 2 + fit.iterations
        if optimizer == "fixed_lipschitz":
            assert fit.moment_evaluations == 2 + fit.iterations
        torch.testing.assert_close(
            (unigram_rows @ fit.coefficients).softmax(0), tilt, atol=1e-7, rtol=1e-7
        )


def test_backtracking_counts_rejected_sparse_moment_trials():
    length = 8
    topology = RelationTopology(
        tapes=(_TAPE,),
        input_tapes=0,
        n_states=length + 1,
        arcs=tuple(
            Arc(source=i, target=i + 1, labels=(0,), weight=0) for i in range(length)
        ),
        initial=(Boundary(state=0, weight=0),),
        final=(Boundary(state=0, weight=0), Boundary(state=length, weight=1)),
        weight_names=("unit", "odds"),
    )
    base = RationalRelation(
        topology, torch.zeros(2, dtype=torch.float64), algebra=LOG_PROB
    )
    model = RationalRelation(
        topology, base._weights().new_tensor([0.0, log(7)]), algebra=LOG_PROB
    )
    exact_target = length * 7 / 8
    options = _POLICY | dict(max_iterations=1)
    for optimizer, expected in (("backtracking", 7), ("fixed_lipschitz", 3)):
        fit = penalized_regular_ngram_projection(
            base,
            model,
            ((0,),),
            penalty=0.0,
            tolerance=1e-10,
            optimizer=optimizer,
            max_moment_evaluations=expected,
            **options,
        )
        assert fit.iterations == 1 and fit.target_moments.item() == pytest.approx(
            exact_target
        )
        assert fit.moment_evaluations == expected
        assert fit.coefficients.item() == pytest.approx(
            (exact_target - length / 2) / 16
        )

    with pytest.raises(RelationLimitError, match="max_moment_evaluations"):
        penalized_regular_ngram_projection(
            base,
            model,
            ((0,),),
            penalty=0.0,
            tolerance=1e-10,
            max_moment_evaluations=6,
            **options,
        )


def test_penalty_selects_the_base_and_representation_changes_with_budget():
    base, _ = _language()
    model, _ = _language(1.2, -0.25)
    strong = penalized_regular_ngram_projection(
        base, model, _FEATURES, penalty=3.0, tolerance=3e-7, **_POLICY
    )
    assert strong.status == "converged"
    assert strong.iterations == 0
    assert strong.active_features == ()
    assert strong.retained_states == base.topology.n_states
    torch.testing.assert_close(strong.log_base_mass, strong.log_normalizer)
    limited = penalized_regular_ngram_projection(
        base,
        model,
        _FEATURES,
        penalty=0.15,
        tolerance=3e-7,
        **(_POLICY | dict(max_iterations=0)),
    )
    assert limited.status == "limit" and limited.optimality_residual > 0


def test_resource_failure_and_nonacyclic_base_are_separate():
    base, _ = _language()
    model, _ = _language()
    with pytest.raises(RelationLimitError, match="max_states"):
        penalized_regular_ngram_projection(
            base,
            model,
            _FEATURES,
            penalty=0.15,
            tolerance=3e-7,
            **(_POLICY | dict(max_states=1)),
        )
    topology = base.topology.with_(
        arcs=(*base.topology.arcs, Arc(source=2, target=2, labels=(0,), weight=0))
    )
    cyclic = RationalRelation(topology, base.module(), algebra=LOG_PROB)
    with pytest.raises(ValueError, match="acyclic productive base support"):
        penalized_regular_ngram_projection(
            cyclic, model, _FEATURES, penalty=0.15, tolerance=3e-7, **_POLICY
        )


def test_unpenalized_fit_recovers_representable_tilt_and_scale():
    base, _ = _language()
    likelihood, _ = _language(0.5, -0.25)
    with torch.inference_mode():
        fit = penalized_regular_ngram_projection(
            base, likelihood, ((0,), (1,)), penalty=0.0, tolerance=3e-7, **_POLICY
        )
    assert fit.status == "converged"
    raw_target = torch.stack([likelihood.weight((word,)) for word in _WORDS])
    fitted = torch.stack([fit.message.weight((word,)) for word in _WORDS])
    torch.testing.assert_close(
        fitted + fit.log_site_scale, raw_target, rtol=1e-5, atol=1e-5
    )
    assert fit.regularization.item() == 0


def test_representable_four_word_tilt_meets_a_tight_iteration_budget():
    base, weights = _language()
    unit = RationalRelation(
        base.topology.with_(final=(Boundary(state=2, weight=2),)),
        weights,
        algebra=LOG_PROB,
    )
    words = tuple(product(range(2), repeat=2))
    topology = RelationTopology(
        tapes=(_TAPE,),
        input_tapes=0,
        n_states=6,
        arcs=tuple(
            arc
            for state, word in enumerate(words, 1)
            for arc in (
                Arc(source=0, target=state, labels=word[:1], weight=0),
                Arc(source=state, target=5, labels=word[1:], weight=state),
            )
        ),
        initial=(Boundary(state=0, weight=0),),
        final=(Boundary(state=5, weight=0),),
        weight_names=("unit", "aa", "ab", "ba", "bb"),
    )
    scores = weights.new_tensor([0.0, 0.8, -0.2, 0.4, -0.5])
    likelihood = RationalRelation(topology, scores, algebra=LOG_PROB)
    fit = penalized_regular_ngram_projection(
        unit,
        likelihood,
        _FEATURES,
        penalty=0.0,
        tolerance=1e-8,
        **(_POLICY | dict(max_iterations=256)),
    )
    assert fit.status == "converged"
    actual = torch.stack([fit.message.weight((word,)) for word in words]).softmax(0)
    torch.testing.assert_close(actual, scores[1:].softmax(0), atol=3e-8, rtol=3e-8)


def test_prefix_group_limit_precedes_group_allocation_and_counts_root(monkeypatch):
    base, _ = _language()
    likelihood, _ = _language(1.2, -0.25)
    options = _POLICY | dict(max_iterations=0)
    calls = []
    build = regular_projection._prefix_indices

    def observed(features):
        groups = build(features)
        calls.append(sum(map(len, groups)))
        return groups

    monkeypatch.setattr(regular_projection, "_prefix_indices", observed)
    # Each unigram contributes to the root and itself. Each bigram
    # contributes to those two prefix groups and its own group.
    cells = 2 * 2 + 4 * 3
    with pytest.raises(RelationLimitError, match="max_prefix_group_cells"):
        penalized_regular_ngram_projection(
            base,
            likelihood,
            _FEATURES,
            penalty=3.0,
            max_prefix_group_cells=cells - 1,
            **options,
        )
    assert calls == []
    fit = penalized_regular_ngram_projection(
        base,
        likelihood,
        _FEATURES,
        penalty=3.0,
        max_prefix_group_cells=cells,
        **options,
    )
    assert fit.status == "converged" and fit.active_features == ()
    assert calls == [cells]

    unpenalized = penalized_regular_ngram_projection(
        base, likelihood, _FEATURES, penalty=0.0, max_prefix_group_cells=0, **options
    )
    assert unpenalized.regularization.item() == 0.0
    assert calls == [cells]


def _suffix_frontier_fixture():
    tape = StringSet(alphabet=FinSet(name="PrefixAndSuffix", cardinality=4))
    suffix_length = 4
    topology = RelationTopology(
        tapes=(tape,),
        input_tapes=0,
        n_states=suffix_length + 2,
        arcs=(
            Arc(source=0, target=1, labels=(0,), weight=0),
            Arc(source=0, target=1, labels=(1,), weight=1),
            *(
                Arc(source=state, target=state + 1, labels=(symbol,), weight=0)
                for state in range(1, suffix_length + 1)
                for symbol in (2, 3)
            ),
        ),
        initial=(Boundary(state=0, weight=0),),
        final=(Boundary(state=suffix_length + 1, weight=0),),
        weight_names=("unit", "first-one"),
    )
    base = RationalRelation(
        topology, torch.zeros(2, dtype=torch.float64), algebra=LOG_PROB
    )
    likelihood = RationalRelation(
        topology, base._weights().new_tensor([0.0, log(4)]), algebra=LOG_PROB
    )
    features = ((1,), *product((2, 3), repeat=2))
    return base, likelihood, features


def test_frontier_saves_measured_sparse_trial_work_with_independent_suffix(
    monkeypatch, record_property
):
    base, likelihood, features = _suffix_frontier_fixture()
    options = _POLICY | dict(penalty=0.03, tolerance=2e-7, optimizer="fixed_lipschitz")
    evaluated = []
    compiled = []
    proxied = []
    moment = regular_projection._MomentPlan.__call__
    compile_ngram = regular_projection.NgramMessagePlan.__init__
    prox = regular_projection._prefix_prox

    def observed_moment(plan, coefficients):
        work = plan._query.work
        evaluated.append((coefficients.numel(), work.active_states, work.active_arcs))
        return moment(plan, coefficients)

    def observed_compile(plan, *args, **kwargs):
        compile_ngram(plan, *args, **kwargs)
        compiled.append(
            (
                len(plan.features),
                plan.n_states,
                len(plan._topology.arcs),
                plan._construction_work,
            )
        )

    def observed_prox(coefficients, groups, threshold):
        proxied.append((coefficients.numel(), sum(group.numel() for group in groups)))
        return prox(coefficients, groups, threshold)

    monkeypatch.setattr(regular_projection._MomentPlan, "__call__", observed_moment)
    monkeypatch.setattr(
        regular_projection.NgramMessagePlan, "__init__", observed_compile
    )
    monkeypatch.setattr(regular_projection, "_prefix_prox", observed_prox)

    def compare(seed):
        evaluated.clear()
        compiled.clear()
        proxied.clear()
        fit = penalized_regular_ngram_projection(
            base,
            likelihood,
            features,
            frontier_seed=seed,
            max_prefix_group_cells=16,
            **options,
        )
        assert fit.moment_evaluations == len(evaluated)
        # The suffix is uniform and independent of the first symbol. At
        # the active optimum, no suffix gradient is left. Two prefix
        # groups penalize the first coordinate, so q(1)=4/5-2*.03.
        assert fit.status == "converged"
        assert fit.fitted_moments.tolist() == pytest.approx(
            [0.74, 0.75, 0.75, 0.75, 0.75], abs=3e-7
        )
        assert fit.active_features == ((1,),)
        assert fit.coefficients[0].item() == pytest.approx(log(0.74 / 0.26), abs=2e-6)
        return fit, tuple(evaluated), tuple(compiled), tuple(proxied)

    # A strict subset fit holds both its groups and the full groups.
    with pytest.raises(RelationLimitError, match="max_prefix_group_cells"):
        penalized_regular_ngram_projection(
            base,
            likelihood,
            features,
            frontier_seed=((1,),),
            max_prefix_group_cells=15,
            **options,
        )

    baseline, full, full_build, full_prox = compare(None)
    frontier, subset, subset_build, subset_prox = compare(((1,),))
    assert frontier.frontier_sizes == (1,) and frontier.frontier_checks == 1
    assert frontier.restricted_moment_evaluations == sum(n == 1 for n, *_ in subset)
    assert len(subset) - frontier.restricted_moment_evaluations == 3
    assert frontier.iterations == baseline.iterations
    torch.testing.assert_close(frontier.objective_change, baseline.objective_change)
    assert sum(arcs for _, _, arcs in subset) < 0.65 * sum(arcs for _, _, arcs in full)
    assert sum(cells for _, cells in subset_prox) < 0.25 * sum(
        cells for _, cells in full_prox
    )
    assert len(subset_build) == len(full_build) + 1
    assert sum(states for _, states, _, _ in subset_build) > sum(
        states for _, states, _, _ in full_build
    )
    for mode, evaluated, compiled, proxied in (
        ("full", full, full_build, full_prox),
        ("frontier", subset, subset_build, subset_prox),
    ):
        record_property(f"{mode}_moment_calls", len(evaluated))
        record_property(f"{mode}_moment_arc_visits", sum(row[2] for row in evaluated))
        record_property(f"{mode}_prefix_group_visits", sum(row[1] for row in proxied))
        record_property(f"{mode}_compile_work", sum(row[3] for row in compiled))


@pytest.mark.parametrize("extra_candidate", [False, True])
def test_full_frontier_check_can_grow_a_child_of_a_zero_parent(
    monkeypatch, extra_candidate
):
    tape = StringSet(alphabet=FinSet(name="Three", cardinality=3))
    topology = RelationTopology(
        tapes=(tape,),
        input_tapes=0,
        n_states=3,
        arcs=(
            Arc(source=0, target=1, labels=(0,), weight=0),
            Arc(source=1, target=2, labels=(1,), weight=1),
            Arc(source=1, target=2, labels=(2,), weight=0),
        ),
        initial=(Boundary(state=0, weight=0),),
        final=(Boundary(state=2, weight=0),),
        weight_names=("unit", "target"),
    )
    base = RationalRelation(
        topology, torch.zeros(2, dtype=torch.float64), algebra=LOG_PROB
    )
    likelihood = RationalRelation(
        topology, base._weights().new_tensor([0.0, log(9)]), algebra=LOG_PROB
    )
    features = ((0,), (0, 1), (2, 2)) if extra_candidate else ((0,), (0, 1))
    options = _POLICY | dict(penalty=0.1, tolerance=1e-9, optimizer="fixed_lipschitz")

    def solve():
        return penalized_regular_ngram_projection(
            base, likelihood, features, frontier_seed=((0,),), **options
        )

    fit = solve()
    # The prefix count is always one. The child distinguishes the words
    # and pays three times the penalty, so q(01)=.9-.3.
    assert fit.status == "converged"
    assert fit.frontier_sizes == (1, 2) and fit.frontier_checks == 2
    assert (fit.restricted_moment_evaluations > 0) is extra_candidate
    assert fit.coefficients[:2].tolist() == pytest.approx([0.0, log(1.5)], abs=1e-8)
    assert fit.fitted_moments[:2].tolist() == pytest.approx([1.0, 0.6], abs=1e-9)
    if extra_candidate:
        assert fit.coefficients[-1].item() == fit.fitted_moments[-1].item() == 0.0

    restricted = penalized_regular_ngram_projection(
        base, likelihood, features[:1], **options
    )
    assert restricted.status == "converged"
    assert restricted.coefficients.tolist() == [0.0]
    assert fit.objective_change.item() < restricted.objective_change.item() - 0.02

    with pytest.raises(RelationLimitError, match="max_moment_evaluations"):
        penalized_regular_ngram_projection(
            base,
            likelihood,
            features,
            frontier_seed=((0,),),
            max_moment_evaluations=fit.moment_evaluations - 1,
            **options,
        )

    no_steps = penalized_regular_ngram_projection(
        base,
        likelihood,
        features,
        frontier_seed=((0,),),
        **(options | dict(max_iterations=0)),
    )
    assert no_steps.status == "limit" and no_steps.iterations == 0
    assert no_steps.frontier_sizes == (1,) and no_steps.optimality_residual > 0.09

    original = regular_projection._proximal_candidate

    def omit_inactive(coefficients, gradient, step, groups, penalty):
        if coefficients.numel() == len(features):
            gradient = gradient.masked_fill(coefficients == 0, 0.0)
        return original(coefficients, gradient, step, groups, penalty)

    monkeypatch.setattr(regular_projection, "_proximal_candidate", omit_inactive)
    mutated = solve()
    assert mutated.status == "converged" and mutated.frontier_sizes == (1,)
    assert abs(mutated.fitted_moments[1].item() - 0.6) > 0.09
