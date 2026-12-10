"""Exhaustive original occurrence oracles for native deterministic path ranking."""

from fractions import Fraction
from math import prod

import didactic.api as dx
import pytest
import torch

from quivers.core.relations import RelationLimitError
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExecutionFailure,
    FixedRelationPathRankRequest,
    FixedRelationPathRankRuntimeProvider,
    QiecModule,
    RuntimeConfiguration,
    discharge_module,
    dumps,
    loads,
    run_named,
)
from quivers.transpile import project_for_target

_MODULE = "checked_ranked_paths"
_SOURCE = """object Letters : FinSet 2
object Wrong : FinSet 2

relation edits [algebra=$ALGEBRA, states=6]
    input Letters
    output Letters
    initial 1 [weight=unit]
    initial 0 [weight=unit]
    arc 1 -> 2 [labels=(0, 0), weight=p]
    arc 1 -> 2 [labels=(0, 0), weight=p]
    arc 1 -> 3 [labels=(eps, eps), weight=unit]
    arc 3 -> 2 [labels=(0, 0), weight=p]
    arc 0 -> 4 [labels=(0, 0), weight=q]
    arc 2 -> 5 [labels=(eps, eps), weight=unit]
    final 0 [weight=unit]
    final 1 [weight=unit]
    final 2 [weight=unit]
    final 4 [weight=unit]
    final 5 [weight=unit]
"""


def _fixture(log_domain=False, *, cyclic=False):
    source = _SOURCE.replace("$ALGEBRA", "logprob" if log_domain else "markov")
    if cyclic:
        source = source.replace(
            "    final 0",
            "    arc 2 -> 2 [labels=(eps, eps), weight=p]\n    final 0",
        )
    compiler = Compiler(parse(source), module_name=_MODULE)
    spec = compiler.relation_specs["edits"]
    names = spec.topology.weight_names
    values = (
        {"unit": 0.0, "p": -1000.0, "q": -999.0}
        if log_domain
        else {"unit": 1.0, "p": 0.25, "q": 0.5}
    )
    parameters = {
        owner: torch.nn.Parameter(torch.tensor(values[name], dtype=torch.float64))
        for name, owner in zip(names, spec.weight_parameters, strict=True)
    }
    request = FixedRelationPathRankRequest(
        relation=spec,
        words=((0,), (0,)),
        k=9,
        trace_capacity=3,
        max_states=32,
        max_work=64,
        max_rank_entries=128,
        max_rank_work=256,
        max_result_cells=64,
    )
    p = spec.weight_parameters[names.index("p")]
    q = spec.weight_parameters[names.index("q")]
    return source, request, parameters, p, q


def _module(source, request, log_domain=False):
    k, capacity = request.k, request.trace_capacity
    score = "LogWeight" if log_domain else "Real"
    type_ = (
        f"(Int * Int[Fin {k}, Fin 2] * Int[Fin {k}, Fin {capacity}] * {score}[Fin {k}])"
    )
    name = request.handler_name
    source += f"""
instance ordering : Compute[Unit, {type_}]
handler {name} for Compute[Unit, {type_}] : {type_} -> {type_} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define ranked : {type_} !{{}} =
    handle ordering with {name} in
        let paths <- perform ordering.apply(unit)
        return paths
"""
    module = Compiler(parse(source), module_name=_MODULE).qiec_module
    loaded = loads(dumps(module))
    assert isinstance(loaded, QiecModule)
    return loaded


def _run(module, provider):
    return run_named(
        module, "ranked", runtime=RuntimeConfiguration(providers=(provider,))
    )


def _enumerate(request, parameters, log_domain, max_arcs=None):
    topology = request.relation.topology
    weights = tuple(parameters[owner] for owner in request.relation.weight_parameters)
    final_slots = {mark.state: mark.weight for mark in topology.final}
    arcs = sorted(
        enumerate(topology.arcs),
        key=lambda record: next(
            (tape for tape, label in enumerate(record[1].labels) if label is not None),
            -1,
        ),
    )
    candidates = []
    zero = -torch.inf if log_domain else 0.0

    def visit(start, state, ids, words, slots):
        if state in final_slots and words == request.words:
            owners = [weights[slot] for slot in (*slots, final_slots[state])]
            raw = [item.item() for item in owners]
            if zero not in raw:
                exact = tuple(map(Fraction, raw))
                score = sum(exact) if log_domain else prod(exact)
                values = torch.stack(owners)
                tensor = values.sum() if log_domain else values.prod()
                used = (*slots, final_slots[state])
                order = (
                    -score,
                    len(used),
                    tuple(used.count(slot) for slot in range(len(weights))),
                    len(ids),
                    marks.index(start),
                    ids,
                )
                candidates.append((score, start, state, ids, tensor, order))
        if max_arcs is not None and len(ids) == max_arcs:
            return
        for arc_id, arc in arcs:
            if arc.source != state:
                continue
            emitted = tuple(
                prefix if label is None else (*prefix, label)
                for prefix, label in zip(words, arc.labels, strict=True)
            )
            if all(
                word[: len(prefix)] == prefix
                for prefix, word in zip(emitted, request.words, strict=True)
            ):
                visit(start, arc.target, (*ids, arc_id), emitted, (*slots, arc.weight))

    marks = [mark.state for mark in topology.initial]
    for mark in topology.initial:
        visit(
            mark.state, mark.state, (), tuple(() for _ in request.words), (mark.weight,)
        )
    # the documented order: larger exact weight, fewer weight uses, fewer
    # uses slot by slot, fewer arcs, then the earlier initial mark and arc
    # occurrence IDs
    ranked = sorted(candidates, key=lambda item: item[5])
    return [item[:5] for item in ranked][: request.k]


def _check_run(run, request, oracle, log_domain):
    assert run.result_type == request.result_type
    count, boundaries, arcs, scores = run.value
    assert count.item() == len(oracle)
    observed = list(zip(boundaries.tolist(), arcs.tolist(), strict=True))
    expected = [
        ([start, stop], list(ids) + [-1] * (request.trace_capacity - len(ids)))
        for _, start, stop, ids, _ in oracle
    ]
    absent = ([-1, -1], [-1] * request.trace_capacity)
    assert observed == expected + [absent] * (request.k - len(oracle))
    assert scores.tolist() == [float(path[0]) for path in oracle] + [
        -torch.inf if log_domain else 0.0
    ] * (request.k - len(oracle))
    return scores[: len(oracle)]


@pytest.mark.parametrize("log_domain", [False, True])
def test_native_rank_keeps_parallel_paths_order_and_live_gradient(log_domain):
    source, request, parameters, p, q = _fixture(log_domain)
    wire = dumps(request)
    request = loads(wire)
    assert isinstance(request, FixedRelationPathRankRequest) and dumps(request) == wire
    module = _module(source, request, log_domain)
    provider = FixedRelationPathRankRuntimeProvider(request, parameters)
    for change in (False, True):
        if change:
            with torch.no_grad():
                parameters[p].copy_(parameters[q])
        oracle = _enumerate(request, parameters, log_domain)
        assert len(oracle) == 7
        ids = {entry[3] for entry in oracle}
        assert (0,) in ids and (1,) in ids
        # with p = q every path weighs q: the three one-arc paths read three
        # slots, and (4,) reads q where (0,) and (1,) read p, the lower slot
        # (declared earlier), so it ranks first; the two-arc paths follow by
        # their initial mark and arc IDs
        tied = [(4,), (0,), (1,), (0, 5), (1, 5), (2, 3), (2, 3, 5)]
        assert oracle[0][3] == (4,)
        if change:
            assert [entry[3] for entry in oracle] == tied
        scores = _check_run(_run(module, provider), request, oracle, log_domain)
        index_weights = scores.new_tensor(range(1, len(oracle) + 1))
        reference = torch.stack([path[-1] for path in oracle])
        actual_gradient = torch.autograd.grad(
            scores @ index_weights, tuple(parameters.values())
        )
        expected_gradient = torch.autograd.grad(
            reference @ index_weights, tuple(parameters.values())
        )
        assert all(
            torch.equal(a, b)
            for a, b in zip(actual_gradient, expected_gradient, strict=True)
        )

    best = request.with_(k=1)
    oracle = _enumerate(best, parameters, log_domain)
    scores = _check_run(
        _run(
            _module(source, best, log_domain),
            FixedRelationPathRankRuntimeProvider(best, parameters),
        ),
        best,
        oracle,
        log_domain,
    )
    p_gradient, q_gradient = torch.autograd.grad(
        scores.sum(), (parameters[p], parameters[q])
    )
    assert p_gradient.item() == 0.0 and q_gradient.item() == 1.0


def test_empty_walks_keep_boundaries_and_absent_rows_look_different():
    source, request, parameters, _, _ = _fixture()
    for words, expected in ((((), ()), 2), (((1,), (1,)), 0)):
        request = request.with_(words=words, trace_capacity=0)
        oracle = _enumerate(request, parameters, False)
        assert len(oracle) == expected
        assert all(not path[3] for path in oracle)
        run = _run(
            _module(source, request),
            FixedRelationPathRankRuntimeProvider(request, parameters),
        )
        _check_run(run, request, oracle, False)
        assert run.value[2].shape == (request.k, 0)


def test_exhaustive_oracle_detects_omitted_parallel_occurrence(monkeypatch):
    source, request, parameters, _, _ = _fixture()
    module = _module(source, request)
    provider = FixedRelationPathRankRuntimeProvider(request, parameters)
    oracle = _enumerate(request, parameters, False)
    _check_run(_run(module, provider), request, oracle, False)
    rows = provider._walks._arcs
    without_parallel = [tuple(edge for edge in row if edge[1] != 1) for row in rows]
    monkeypatch.setattr(provider._walks, "_arcs", without_parallel)
    # the ranked graph is derived from the arcs once; derive it again
    monkeypatch.delitem(vars(provider._walks), "_ranked_graph")
    mutated = _run(module, provider)
    assert mutated.value[0].item() == len(oracle) - 2
    with pytest.raises(AssertionError):
        _check_run(mutated, request, oracle, False)


def test_structural_budgets_live_selected_capacity():
    source, request, parameters, p, q = _fixture()
    # the ranked graph: a virtual start with the two initial marks, then
    # the observation states (1, 0), (0, 0), (3, 0), (2, 1), (4, 1) and
    # (5, 1); a state's ways on are its arcs and its final weight
    ways = (2, 3, 1, 1, 2, 1, 1)
    # acyclic, so each way on is relaxed once and sorted with at most
    # bitlen(w) comparisons each
    setup = sum(w * (1 + w.bit_length()) for w in ways)
    # the longest accepting path is mark, arc 2, arc 3, arc 5: at most
    # k * (4 + 1) queue entries, fewer than the k prefixes per state allow
    reached = ways[0] + request.k * sum(ways[1:])
    entries = min(reached, request.k * (4 + 1))
    rank_work = 3 + setup + entries
    rank_entries = len(ways) * request.k
    result_cells = 1 + request.k * (request.trace_capacity + 3)
    request = request.with_(
        max_rank_entries=rank_entries,
        max_rank_work=rank_work,
        max_result_cells=result_cells,
    )
    assert (setup, reached, entries) == (29, 83, 45)
    assert rank_work == 77 and rank_entries == 63 and result_cells == 55
    FixedRelationPathRankRuntimeProvider(request, parameters)
    for name, cap in (("max_rank_entries", rank_entries), ("max_rank_work", rank_work)):
        with pytest.raises(RelationLimitError, match=name):
            FixedRelationPathRankRuntimeProvider(
                request.with_(**{name: cap - 1}), parameters
            )
    with pytest.raises(dx.ValidationError, match="max_result_cells"):
        request.with_(max_result_cells=result_cells - 1)
    with pytest.raises(RelationLimitError, match="max_work"):
        FixedRelationPathRankRuntimeProvider(request.with_(max_work=0), parameters)

    # the first three paths have one arc each, (4,) at weight q and (0,),
    # (1,) at weight p; with q = p * p, (0, 5) at weight p takes the third
    # row and has two arcs
    narrow = request.with_(k=3, trace_capacity=1)
    module = _module(source, narrow)
    provider = FixedRelationPathRankRuntimeProvider(narrow, parameters)
    assert _run(module, provider).value[2].tolist() == [[4], [0], [1]]
    with torch.no_grad():
        parameters[q].copy_(parameters[p] * parameters[p])
    with pytest.raises(ExecutionFailure, match="selected path exceeds trace_capacity"):
        _run(module, provider)


@pytest.mark.parametrize("log_domain", [False, True])
def test_cyclic_observation_ranks_paths_through_the_cycle(log_domain):
    source, request, parameters, p, q = _fixture(log_domain, cyclic=True)
    module = _module(source, request, log_domain)
    provider = FixedRelationPathRankRuntimeProvider(request, parameters)
    # arc 6 loops at state 2 with weight p, so a path with n observation
    # arcs passes it at least n - 3 times and weighs at most
    # q * p ** (n - 3); every path of seven or more arcs therefore weighs
    # less than the ninth path of at most six arcs, and the oracle over
    # paths of at most six arcs holds the first nine paths
    oracle = _enumerate(request, parameters, log_domain, max_arcs=6)
    exact = {
        name: Fraction(parameters[owner].item()) for name, owner in (("p", p), ("q", q))
    }
    omitted = (
        exact["q"] + 4 * exact["p"] if log_domain else exact["q"] * exact["p"] ** 4
    )
    assert oracle[-1][0] > omitted
    # the seven acyclic paths come first; the two one-loop paths with a
    # single other arc tie on weight p * p and on uses, and follow by arc IDs
    assert [entry[3] for entry in oracle] == [
        (4,),
        (0,),
        (1,),
        (0, 5),
        (1, 5),
        (2, 3),
        (2, 3, 5),
        (0, 6),
        (1, 6),
    ]
    scores = _check_run(_run(module, provider), request, oracle, log_domain)
    reference = torch.stack([path[-1] for path in oracle])
    weights = scores.new_tensor(range(1, len(oracle) + 1))
    actual = torch.autograd.grad(scores @ weights, tuple(parameters.values()))
    expected = torch.autograd.grad(reference @ weights, tuple(parameters.values()))
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_cyclic_observation_above_one_has_no_best_path():
    source, request, parameters, p, _ = _fixture(cyclic=True)
    module = _module(source, request)
    provider = FixedRelationPathRankRuntimeProvider(request, parameters)
    with torch.no_grad():
        parameters[p].fill_(2.0)
    with pytest.raises(ExecutionFailure, match="weight above one"):
        _run(module, provider)


def test_same_shape_substitution_and_foreign_targets_refuse():
    source, request, parameters, _, _ = _fixture()
    module = _module(source, request)
    for modified in (
        request.with_(words=((1,), (1,))),
        request.with_(
            relation=request.relation.with_(tapes=(("Wrong", 2), ("Letters", 2)))
        ),
    ):
        assert (
            modified.result_type == request.result_type
            and modified.handler_name != request.handler_name
        )
        with pytest.raises(ExecutionFailure, match="unknown fixed relation handler"):
            _run(module, FixedRelationPathRankRuntimeProvider(modified, parameters))
    report = project_for_target(module, discharge_module(module), "stan")
    assert any(
        item.computation == "ranked" and request.handler_name in item.reason
        for item in report.obstacles
    )
