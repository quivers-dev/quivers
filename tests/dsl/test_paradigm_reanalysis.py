"""Exhaustive collapsed joints and transition oracles for bounded paradigms."""

from collections import Counter
from fractions import Fraction
from itertools import product
import math
from pathlib import Path

import pytest
import torch

from docs.examples.helpers import paradigm_reanalysis as gallery
import quivers.core.relations as relation_core
from quivers.core.relations.conditional import ConditionalStringQuery

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExecutionFailure,
    FixedRelationRequest,
    FixedRelationRuntimeProvider,
    QiecModule,
    dumps,
    loads,
    run_program,
    sample_program,
)
from quivers.transpile import UnsupportedConstruct, transpile


SOURCE = (
    Path(__file__).resolve().parents[2] / "docs/examples/qiec/paradigm-reanalysis.qvr"
).read_text()
NAME = "morphology_example"
WORDS = (0, 1, 0)
PARTITIONS = ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2))
STATES = tuple(product(PARTITIONS, product(range(2), repeat=3)))


def _rising(start, count):
    return math.prod(start + i for i in range(count))


def _channels(parallel):
    """Literal accepting-path sums on each leaf, independent of the graph engine."""

    def constant(numerator, denominator):
        if isinstance(parallel, torch.Tensor):
            return parallel.new_tensor(numerator / denominator)
        return Fraction(numerator, denominator)

    return (
        (
            ((2 + parallel) / (3 + parallel), 1 / (3 + parallel)),
            (constant(1, 3), constant(2, 3)),
        ),
        ((constant(1, 4), constant(3, 4)), (constant(3, 4), constant(1, 4))),
    )


def _joint(words, state, parallel, alpha, beta, *, item_per_token=False):
    """Enumerate every complete paradigm for each exchangeable CRP block."""
    tables, seats = state
    channel = _channels(parallel)
    labels = set(tables)
    total = alpha ** len(labels) / _rising(alpha, len(words))
    for label in labels:
        members = tuple(i for i, table in enumerate(tables) if table == label)
        size = len(members)
        total = total * math.factorial(size - 1) / _rising(beta, size)
        for seat, prior in enumerate((Fraction(13, 20), Fraction(7, 20))):
            total = total * _rising(
                beta * float(prior) if isinstance(beta, torch.Tensor) else beta * prior,
                sum(seats[i] == seat for i in members),
            )
        block_evidence = 0
        for lemma, lemma_prior in enumerate((Fraction(3, 5), Fraction(2, 5))):
            for forms in product(range(2), repeat=2):
                if any(forms[seats[i]] != words[i] for i in members):
                    continue
                useful = tuple(seats[i] for i in members) if item_per_token else (0, 1)
                # In the mutation each token receives a fresh spelling draw
                # conditional on the lemma, using the same lock by mistake.
                if item_per_token and any(
                    seat not in useful and forms[seat] != 0 for seat in (0, 1)
                ):
                    continue
                probability = math.prod(
                    channel[seat][lemma][forms[seat]] for seat in useful
                )
                block_evidence += probability * (
                    float(lemma_prior)
                    if isinstance(probability, torch.Tensor)
                    else lemma_prior
                )
        total = total * block_evidence
    return total


def _canonical(labels):
    names = {}
    return tuple(names.setdefault(label, len(names)) for label in labels)


def _without(values, possible_index):
    return tuple(value for i, value in enumerate(values) if i != possible_index)


def _removed(state, held):
    tables, seats = state
    return _canonical(_without(tables, held)), _without(seats, held)


def _placed(state, held, encoded):
    tables, seats = map(list, state)
    tables[held], seats[held] = divmod(encoded, 2)
    return tuple(tables), tuple(seats)


def _first_unused(tables, held):
    return min(set(range(3)) - set(_without(tables, held)))


@pytest.fixture(scope="module")
def _compiled():
    compiler = Compiler(parse(SOURCE), module_name=NAME)
    wire = dumps(compiler.qiec_module)
    module = loads(wire)
    assert isinstance(module, QiecModule) and dumps(module) == wire
    return compiler.relation_specs, module


def _providers(relations, parallel):
    raw = {
        "one": 1.0,
        "present_same": 2.0,
        "present_change": 1.0,
        "past_same": 1.0,
        "past_change": 3.0,
        "parallel": parallel,
    }
    providers = []
    for name, spec in relations.items():
        weights = {
            parameter: torch.as_tensor(raw[key], dtype=parallel.dtype)
            for key, parameter in zip(
                spec.weight_names, spec.weight_parameters, strict=True
            )
        }
        for lemma, word in product(range(2), repeat=2):
            request = FixedRelationRequest(
                relation=spec,
                operation="conditional_log_prob",
                words=((lemma,), (word, 2)),
                max_states=24,
                max_work=192,
            )
            providers.append(
                FixedRelationRuntimeProvider.for_score(
                    f"{name}_{lemma}{word}", request, weights
                )
            )
    return tuple(providers)


def _run(module, providers, words, state, held, alpha, beta, placement=None):
    tables, seats = state
    data = {
        "words": words,
        "tables": tables,
        "seats": seats,
        "held": held,
        "table_concentration": alpha,
        "seat_concentration": beta,
    }
    if placement is None:
        return sample_program(
            module,
            "reassign",
            data=data,
            providers=providers,
            distributions=TensorBackend(),
        )
    return run_program(
        module,
        "reassign",
        data=data,
        sites={"placement": placement},
        providers=providers,
        distributions=TensorBackend(),
    )


def _switch(result):
    tables, slots, logits, predictive, placement = result.value
    assert isinstance(tables, torch.Tensor) and tables.dtype == torch.int64
    assert isinstance(slots, torch.Tensor) and slots.dtype == torch.int64
    return (
        (tuple(tables.tolist()), tuple(slots.tolist())),
        logits,
        predictive,
        int(placement),
    )


def _matching(state, held):
    return tuple(
        other for other in STATES if _removed(other, held) == _removed(state, held)
    )


def test_every_positive_collapsed_state_has_a_stationary_qvr_coordinate_kernel(
    _compiled,
):
    relations, module = _compiled
    params = (Fraction(1, 2), Fraction(13, 10), Fraction(11, 10))
    providers = _providers(
        relations, torch.tensor(float(params[0]), dtype=torch.float64)
    )
    unnormalized = {state: _joint(WORDS, state, *params) for state in STATES}
    positive = tuple(state for state in STATES if unnormalized[state] > 0)
    values = torch.tensor(
        [float(unnormalized[state]) for state in positive], dtype=torch.float64
    )
    posterior = values / values.sum()
    assert len(STATES) == 40 and len(positive) == 26
    count = len(positive)
    locations = {state: index for index, state in enumerate(positive)}
    update_cache = {}
    sweep = torch.eye(count, dtype=torch.float64)
    for held in range(3):
        kernel = torch.zeros((count, count), dtype=torch.float64)
        for i, state in enumerate(positive):
            cache_key = held, _without(state[0], held), _without(state[1], held)
            if cache_key not in update_cache:
                fresh = 2 * _first_unused(state[0], held)
                result = _run(
                    module,
                    providers,
                    WORDS,
                    state,
                    held,
                    float(params[1]),
                    float(params[2]),
                    fresh,
                )
                after, logits, predictive, selected = _switch(result)
                assert selected == fresh and after == _placed(state, held, fresh)
                snapshot = gallery.ParadigmAssignments(WORDS, *state)
                cached, next_snapshot = snapshot.step(
                    module,
                    providers,
                    held=held,
                    placement=fresh,
                    table_concentration=float(params[1]),
                    seat_concentration=float(params[2]),
                )
                cached_logits, cached_predictive, cached_ordinal = cached.value
                assert int(cached_ordinal) == fresh
                assert (next_snapshot.tables, next_snapshot.seats) == after
                torch.testing.assert_close(cached_logits, logits)
                torch.testing.assert_close(cached_predictive, predictive)
                torch.testing.assert_close(cached.log_joint, result.log_joint)
                update_cache[cache_key] = logits.exp(), predictive.exp()
            probabilities, spelling = update_cache[cache_key]
            old_mass = _joint(_without(WORDS, held), _removed(state, held), *params)
            mass = sum(unnormalized[other] for other in _matching(state, held))
            torch.testing.assert_close(
                spelling, spelling.new_tensor(float(mass / old_mass))
            )
            for placement, probability in enumerate(probabilities):
                if probability == 0:
                    continue
                labels, seats = _placed(state, held, placement)
                destination = locations[(_canonical(labels), seats)]
                assert kernel[i, destination] == 0
                kernel[i, destination] = probability
            expected = values.new_tensor(
                [
                    float(unnormalized[other] / mass)
                    if _removed(other, held) == _removed(state, held)
                    else 0.0
                    for other in positive
                ]
            )
            torch.testing.assert_close(kernel[i], expected)
        flow = posterior[:, None] * kernel
        torch.testing.assert_close(flow, flow.T, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(
            posterior @ kernel, posterior, rtol=1e-12, atol=1e-14
        )
        sweep = sweep @ kernel
    torch.testing.assert_close(posterior @ sweep, posterior, rtol=1e-12, atol=1e-14)


def test_draw_replay_refit_and_actual_repeated_reassignment(_compiled):
    relations, module = _compiled
    theta = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    alpha = theta.new_tensor(1.3, requires_grad=True)
    beta = theta.new_tensor(1.1, requires_grad=True)
    parameters = (theta, alpha, beta)
    providers = _providers(relations, theta)
    initial = ((0, 1, 0), (0, 0, 0))
    # Move the old singleton to an empty seat in an existing table, then
    # remove one of two tokens locking the same cell and split it off.
    state = initial
    for held, placement in ((1, 1), (0, 2), (2, 2)):
        result = _run(module, providers, WORDS, state, held, alpha, beta, placement)
        after, logits, predictive, selected = _switch(result)
        assert after == _placed(state, held, selected) and selected == placement
        normalized_after = (_canonical(after[0]), after[1])
        score = _joint(WORDS, normalized_after, *parameters)
        old = _joint(_without(WORDS, held), _removed(state, held), *parameters)
        marginal = sum(
            _joint(WORDS, other, *parameters) for other in _matching(state, held)
        )
        torch.testing.assert_close(predictive, (marginal / old).log())
        torch.testing.assert_close(logits[placement], (score / marginal).log())
        torch.testing.assert_close(result.log_joint, (score / old).log())
        if held == 1:
            repeated = _joint(WORDS, normalized_after, *parameters, item_per_token=True)
            repeated_old = _joint(
                _without(WORDS, held),
                _removed(state, held),
                *parameters,
                item_per_token=True,
            )
            assert ((repeated / repeated_old).log() - result.log_joint).abs() > 1e-3
        grads = torch.autograd.grad(result.log_joint, parameters)
        expected = torch.autograd.grad((score / old).log(), parameters)
        torch.testing.assert_close(grads, expected)
        with torch.no_grad():
            theta.add_(0.08 * grads[0])
        state = after

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        sampled = _run(module, providers, WORDS, initial, 1, alpha, beta)
    af, logits, predictive, selected = _switch(sampled)
    replayed = _run(module, providers, WORDS, initial, 1, alpha, beta, selected)
    rf, replay_logits, replay_predictive, choice = _switch(replayed)
    assert af == rf and selected == choice and logits[selected].isfinite()
    torch.testing.assert_close(logits, replay_logits)
    torch.testing.assert_close(predictive, replay_predictive)
    torch.testing.assert_close(sampled.log_joint, replayed.log_joint)
    assert logits[0].isneginf() and logits[4:].isneginf().all()
    scored_pairs = [
        str(event.detail.get("computation"))
        for event in sampled.result.trace
        if event.event == "call.entered"
    ]
    for inflection, lemma, word in product(("present", "past"), range(2), range(2)):
        assert scored_pairs.count(f"{inflection}_{lemma}{word}") == 1

    other_words = (0, 0, 0)
    other = _run(module, providers, other_words, initial, 1, alpha, beta, 2)
    torch.testing.assert_close(
        predictive.exp() + _switch(other)[2].exp(), predictive.new_ones(())
    )
    impossible = _run(module, providers, WORDS, initial, 1, alpha, beta, 0)
    assert impossible.log_joint.isneginf()


def test_equal_spellings_do_not_merge_tables_and_invalid_evidence_refuses(_compiled):
    relations, module = _compiled
    providers = _providers(relations, torch.tensor(0.5, dtype=torch.float64))
    # The two retained tables have identical occupied spellings and counts.
    # Their labels remain distinct, and only the remaining label is vacant.
    state = ((0, 2, 1), (0, 0, 0))
    result = _run(module, providers, WORDS, state, 1, 1.3, 1.1, 4)
    after, logits, _, _ = _switch(result)
    assert after[0] == (0, 2, 1) and logits[1] == logits[3]
    assert logits[0].isneginf() and logits[2].isneginf()
    assert logits[4:].isfinite().all()

    invalid_state = ((0, 0, 1), (0, 0, 0))
    with pytest.raises(ExecutionFailure, match="finite strictly positive"):
        _run(module, providers, WORDS, invalid_state, 2, 1.3, 1.1, 2)


def test_reachable_relation_requests_keep_the_target_refusal():
    with pytest.raises(UnsupportedConstruct) as error:
        transpile(parse(SOURCE), target="pyro")
    assert tuple(error.value.kinds) == ("relation_decl", "relation_score_decl")


def test_cached_reanalysis_preserves_live_oracles_and_reuses_structure(
    _compiled, monkeypatch
):
    relations, module = _compiled
    theta = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    alpha = theta.new_tensor(1.3, requires_grad=True)
    beta = theta.new_tensor(1.1, requires_grad=True)
    params = (theta, alpha, beta)
    providers = _providers(relations, theta)
    snapshot = gallery.ParadigmAssignments(WORDS, (0, 1, 0), (0, 0, 0))

    query_work = []
    count_deltas = []
    construct = relation_core._compile_paths
    update = gallery._bump

    def track_query(*args, **kwargs):
        plan = construct(*args, **kwargs)
        query_work.append(plan.work)
        return plan

    def track_update(counts, table, seat, word, delta):
        count_deltas.append((table, seat, word, delta))
        return update(counts, table, seat, word, delta)

    monkeypatch.setattr(relation_core, "_compile_paths", track_query)
    monkeypatch.setattr(gallery, "_bump", track_update)

    for step, (held, placement) in enumerate(((1, 1), (0, 2), (2, 2), (1, 3))):
        query_work.clear()
        count_deltas.clear()
        before = snapshot
        state = before.tables, before.seats
        result, snapshot = before.step(
            module,
            providers,
            held=held,
            table_concentration=alpha,
            seat_concentration=beta,
            placement=placement,
        )
        logits, predictive, ordinal = result.value
        assert int(ordinal) == placement
        assert (snapshot.tables, snapshot.seats) == _placed(state, held, placement)
        assert count_deltas == [
            (state[0][held], state[1][held], WORDS[held], -1),
            (*divmod(placement, 2), WORDS[held], 1),
        ]
        assert len(query_work) == (8 if step == 0 else 0)
        if step == 0:
            assert sum(work.active_states for work in query_work) == 24
            assert sum(work.active_arcs for work in query_work) == 17
        spelling_calls = tuple(
            str(event.detail["computation"])
            for event in result.result.trace
            if event.event == "call.entered"
            and event.detail.get("computation")
            in {
                f"{inflection}_{lemma}{word}"
                for inflection, lemma, word in product(
                    ("present", "past"), range(2), range(2)
                )
            }
        )
        assert len(spelling_calls) == len(set(spelling_calls)) == 8
        counts = Counter(zip(snapshot.tables, snapshot.seats, WORDS, strict=True))
        for table, seat, word in product(range(3), range(2), range(2)):
            assert snapshot._counts[table][seat][word] == counts[table, seat, word]
        for table in {0, 1, 2} - {state[0][held], placement // 2}:
            assert before._counts[table] is snapshot._counts[table]

        masses = [
            _joint(WORDS, (_canonical(tables), seats), *params)
            for tables, seats in (_placed(state, held, cell) for cell in range(6))
        ]
        occupied = set(_without(state[0], held))
        allowed = occupied | {_first_unused(state[0], held)}
        normalizer = sum(
            mass for cell, mass in enumerate(masses) if cell // 2 in allowed
        )
        retained_joint = _joint(_without(WORDS, held), _removed(state, held), *params)
        expected_logits = torch.stack(
            [
                (masses[cell] / normalizer).log()
                if cell // 2 in allowed
                else logits.new_full((), -torch.inf)
                for cell in range(6)
            ]
        )
        torch.testing.assert_close(logits, expected_logits)
        torch.testing.assert_close(predictive, (normalizer / retained_joint).log())
        expected_joint = (masses[placement] / retained_joint).log()
        torch.testing.assert_close(result.log_joint, expected_joint)
        torch.testing.assert_close(
            torch.autograd.grad(result.log_joint, params),
            torch.autograd.grad(expected_joint, params),
        )

        with torch.no_grad():
            theta.add_(0.25)
            alpha.add_(0.125)
            beta.add_(0.125)


def test_rebuilding_output_plans_repeats_construction_on_identical_data(
    _compiled, monkeypatch
):
    relations, module = _compiled
    theta = torch.tensor(0.5, dtype=torch.float64)
    initial = gallery.ParadigmAssignments(WORDS, (0, 1, 0), (0, 0, 0))
    meta = dict(held=1, placement=1, table_concentration=1.3, seat_concentration=1.1)
    work = []
    construct = relation_core._compile_paths

    def track_query(*args, **kwargs):
        plan = construct(*args, **kwargs)
        work.append(plan.work.candidate_arcs)
        return plan

    monkeypatch.setattr(relation_core, "_compile_paths", track_query)
    original = _providers(relations, theta)
    for expected_builds in (8, 0):
        work.clear()
        retained, _ = initial.step(module, original, **meta)
        assert len(work) == expected_builds
    monkeypatch.setattr(
        ConditionalStringQuery,
        "_fixed_log_prob",
        lambda query, words: lambda: query.log_prob(words),
    )
    rebuilding = _providers(relations, theta)
    for _ in range(2):
        work.clear()
        rebuilt, _ = initial.step(module, rebuilding, **meta)
        assert len(work) == 8 and sum(work) == 17
        torch.testing.assert_close(retained.log_joint, rebuilt.log_joint)


def test_snapshot_refuses_missing_removal_and_detects_stale_counts(
    _compiled, monkeypatch
):
    relations, module = _compiled
    providers = _providers(relations, torch.tensor(0.5, dtype=torch.float64))
    old = gallery.ParadigmAssignments(WORDS, (0, 1, 0), (0, 0, 0))
    alphas = dict(table_concentration=1.3, seat_concentration=1.1)
    impossible, unchanged = old.step(module, providers, held=1, placement=0, **alphas)
    assert impossible.log_joint.isneginf() and unchanged is old

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        sampled, sampled_state = old.step(module, providers, held=1, **alphas)
    selected = int(sampled.value[2])
    replayed, replay_state = old.step(
        module, providers, held=1, placement=selected, **alphas
    )
    assert replay_state == sampled_state
    torch.testing.assert_close(sampled.log_joint, replayed.log_joint)

    _, current = old.step(module, providers, held=1, placement=1, **alphas)
    res, _ = current.step(module, providers, held=0, placement=2, **alphas)
    stale = old._held_out(1)
    with monkeypatch.context() as mutant:
        mutant.setattr(
            gallery.ParadigmAssignments, "_held_out", lambda self, held: stale
        )
        wrong, _ = current.step(module, providers, held=0, placement=2, **alphas)
    assert res.value[0][0].isfinite() and wrong.value[0][0].isfinite()
    assert not torch.isclose(res.value[0][0], wrong.value[0][0])
    assert res.value[0][1].isneginf() and wrong.value[0][1].isfinite()

    original_counts = current._counts
    with monkeypatch.context() as mutant:
        mutant.setattr(
            gallery.ParadigmAssignments, "_held_out", lambda self, held: self._counts
        )
        with pytest.raises(ExecutionFailure, match="finite strictly positive"):
            current.step(module, providers, held=0, placement=2, **alphas)
    assert current._counts is original_counts


def test_snapshot_checks_retained_locks_after_removal(_compiled):
    relations, module = _compiled
    providers = _providers(relations, torch.tensor(0.5, dtype=torch.float64))
    snapshot = gallery.ParadigmAssignments(WORDS, (0, 0, 1), (0, 0, 0))
    alphas = dict(table_concentration=1.3, seat_concentration=1.1)
    with pytest.raises(ExecutionFailure, match="finite strictly positive"):
        snapshot.step(module, providers, held=2, placement=2, **alphas)
    good, final = snapshot.step(module, providers, held=1, placement=3, **alphas)
    assert good.log_joint.isfinite()
    assert final.tables == (0, 1, 1) and final.seats == (0, 1, 0)
