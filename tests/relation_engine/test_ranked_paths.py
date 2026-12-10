"""Best, ranked, and sampled paths of compiled plans, against path enumeration.

The oracle enumerates every accepting path of a generated machine at its
observation, each as its uses of every weight name and its words. Sorting
those paths by the documented order (weight, exactly; fewest uses; words
of the free tapes, shorter first, then in symbol order; uses unit by unit)
gives the ranking the engine must return, record for record, for the k
best paths and for the best path of each of the k best distinct words.

An unobserved tape is summed by the oracle over words up to a length
`BOUND`. Every arc of a generated machine weighs at most the largest arc
value, below one, and a word of length `n` on a tape needs `n` arcs, so a
path that writes a longer word weighs at most the largest initial weight
times the largest arc weight to the power `BOUND + 1` times the largest
final weight. The oracle's ranking is complete above that weight, and the
two rankings are compared on every path above it.

Sampling draws are checked by a chi-square test against the exact law of
the enumerated paths, on acyclic plans where the enumeration is complete.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from math import log

import numpy as np
import pytest
import torch
from scipy.stats import chi2

from quivers.core.algebras import MARKOV
from quivers.core.relations.engine import (
    Leaf,
    Limits,
    NumpyBackend,
    PlanEvaluator,
    leaf_arrays,
)
from quivers.core.relations.engine.arcweight_backend import (
    ArcWeightBackend,
    arcweight_module,
)
from quivers.core.relations.engine.evaluate import LOG, REAL
from quivers.core.relations.engine.paths import (
    PathRanking,
    PathSampler,
    PlanPath,
    path_slots,
    path_words,
)
from quivers.core.relations.paths import _PathWalks
from quivers.core.relations.queries import RelationLimitError
from quivers.core.relations.ranking import RankedPath
from tests.oracles.relation_paths import Oracle, Path, primitive
from tests.oracles.relation_random import Case, case
from tests.relation_engine.helpers import topology_of

SEEDS = range(160)
"""The pinned generated cases."""

BOUND = 3
"""The longest word the oracle enumerates on an unobserved tape."""

K = 5
"""The number of ranked paths compared."""

BACKENDS = [
    "numpy",
    pytest.param(
        "arcweight",
        marks=pytest.mark.skipif(
            arcweight_module() is None,
            reason="the optional arcweight package is not installed",
        ),
    ),
]
"""The plan compilers, ArcWeight where its optional package is installed."""

type Record = tuple[Fraction, int, tuple[tuple[int, ...], ...], tuple[int, ...]]
type Outcome = tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]
"""The uses of every slot and the words of every tape: what a draw shows."""


def _generated(seed: int) -> Case:
    """A small consuming machine: the oracle enumerates its paths."""
    return case(seed, consuming=True, max_states=4, max_tapes=2)


def _evaluator(generated: Case, backend: str) -> tuple[PlanEvaluator, tuple[str, ...]]:
    """The plan of a case's observation, with the name of each slot."""
    topology, names = topology_of(generated.relation)
    leaf, tables = leaf_arrays(topology)
    compiler = ArcWeightBackend() if backend == "arcweight" else NumpyBackend()
    plan = compiler.compile_plan(
        (leaf,),
        Leaf(index=0),
        generated.observed,
        Limits(max_states=None, max_work=None),
    )
    return PlanEvaluator(plan, tables, None), names


def _values(generated: Case, names: tuple[str, ...], logs: bool) -> list[float]:
    """The weight of every slot: its log, or its value."""
    return [
        log(generated.values[name]) if logs else generated.values[name]
        for name in names
    ]


def _weight(counts: Counter[int], slots: list[float], logs: bool) -> Fraction:
    """The exact weight of uses of slots."""
    if logs:
        return sum(
            (count * Fraction(slots[slot]) for slot, count in counts.items()),
            Fraction(0),
        )
    total = Fraction(1)
    for slot, count in counts.items():
        total *= Fraction(slots[slot]) ** count
    return total


def _record(
    counts: Counter[int],
    words: tuple[tuple[int, ...], ...],
    free: tuple[int, ...],
    slots: list[float],
    logs: bool,
) -> Record:
    """The ranked properties of a path, dense uses in slot order."""
    return (
        _weight(counts, slots, logs),
        sum(counts.values()),
        tuple(words[tape] for tape in free),
        tuple(counts.get(slot, 0) for slot in range(len(slots))),
    )


def _order(record: Record) -> tuple:
    """The documented order, written independently of the engine."""
    weight, uses, words, dense = record
    return (-weight, uses, tuple((len(word), word) for word in words), dense)


def _oracle_records(
    generated: Case, names: tuple[str, ...], slots: list[float], logs: bool
) -> list[Record]:
    """Every enumerated path as a record, sorted by the documented order."""
    free = tuple(t for t, word in enumerate(generated.observed) if word is None)
    index = {name: slot for slot, name in enumerate(names)}
    paths: list[Path] = Oracle().observe(
        generated.relation,
        generated.observed,
        [BOUND] * len(generated.observed),
    )
    records = [
        _record(
            Counter({index[name]: count for name, count in path.uses}),
            path.words,
            free,
            slots,
            logs,
        )
        for path in paths
    ]
    return sorted(records, key=_order)


def _engine_record(
    evaluator: PlanEvaluator,
    path: PlanPath,
    free: tuple[int, ...],
    slots: list[float],
    logs: bool,
) -> Record:
    """The record of an engine path."""
    return _record(
        Counter(path_slots(evaluator, path)),
        path_words(evaluator, path),
        free,
        slots,
        logs,
    )


def _floor(generated: Case, logs: bool) -> Fraction:
    """A weight every path writing a word longer than `BOUND` stays at or below.

    With every tape observed, every path is enumerated and the floor is the
    semiring's zero.
    """
    relation = generated.relation
    if all(word is not None for word in generated.observed):
        return Fraction(-(10**9)) if logs else Fraction(0)
    values = generated.values
    initial = max(Fraction(values[name]) for _, name in relation.initial)
    final = max(Fraction(values[name]) for _, name in relation.final)
    arc = max(Fraction(values[name]) for *_, name in relation.arcs)
    assert arc < 1
    bound = initial * arc ** (BOUND + 1) * final
    if logs:
        # the log of a rational bound, rounded up by a margin far above the
        # rounding of a float logarithm
        return Fraction(log(bound)) + Fraction(1, 10**9)
    return bound


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("logs", [True, False], ids=["log", "real"])
def test_ranked_paths_follow_the_documented_order(backend: str, logs: bool) -> None:
    compared = 0
    for seed in SEEDS:
        generated = _generated(seed)
        evaluator, names = _evaluator(generated, backend)
        slots = _values(generated, names, logs)
        free = tuple(t for t, word in enumerate(generated.observed) if word is None)
        ranking = PathRanking(evaluator, slots, LOG if logs else REAL, free)
        expected = _oracle_records(generated, names, slots, logs)
        floor = _floor(generated, logs)
        above = [record for record in expected if record[0] > floor][:K]
        found = [
            _engine_record(evaluator, path, free, slots, logs)
            for path in ranking.ranked(K)
        ]
        assert [record for record in found if record[0] > floor] == above, (
            generated.source()
        )
        if not expected and not free:
            # every path is enumerated when every tape is observed
            assert found == []
            with pytest.raises(ValueError, match="no accepting path"):
                ranking.best()
            continue
        if expected and expected[0][0] > floor:
            best = _engine_record(evaluator, ranking.best(), free, slots, logs)
            assert best == expected[0], generated.source()
        compared += len(above)
    # the comparison is not vacuous: hundreds of ranked paths lie above the floor
    assert compared > 300


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("logs", [True, False], ids=["log", "real"])
def test_distinct_words_are_ranked_by_their_best_path(backend: str, logs: bool) -> None:
    compared = 0
    for seed in SEEDS:
        generated = _generated(seed)
        free = tuple(t for t, word in enumerate(generated.observed) if word is None)
        if not free:
            continue
        evaluator, names = _evaluator(generated, backend)
        slots = _values(generated, names, logs)
        ranking = PathRanking(evaluator, slots, LOG if logs else REAL, free)
        firsts: dict[tuple[tuple[int, ...], ...], Record] = {}
        for record in _oracle_records(generated, names, slots, logs):
            firsts.setdefault(record[2], record)
        floor = _floor(generated, logs)
        above = [record for record in firsts.values() if record[0] > floor][:K]
        found = [
            _engine_record(evaluator, path, free, slots, logs)
            for path in ranking.ranked(K, distinct=True)
        ]
        assert len({record[2] for record in found}) == len(found)
        assert [record for record in found if record[0] > floor] == above, (
            generated.source()
        )
        compared += len(above)
    assert compared > 100


def test_ranking_ties_resolve_by_uses_then_words_then_units() -> None:
    # a two-tape machine whose three paths at input (0,) all weigh 1/4:
    # arc 0 writes 1 and uses a once, arc 1 writes 0 and uses b once, and
    # arcs 2 and 3 write 0 then nothing and use c twice, so the order is
    # uses (arc 2-3 last), then words (0 before 1)
    relation = primitive(
        [1, 2],
        1,
        [
            (0, 1, (0, 1), "a"),
            (0, 1, (0, 0), "b"),
            (0, 2, (0, 0), "c"),
            (2, 1, (None, None), "c"),
        ],
        [(0, "one")],
        [(1, "one")],
    )
    values = {"a": 0.25, "b": 0.25, "c": 0.5, "one": 1.0}
    generated = Case(relation, values, ((0,), None), 0)
    topology, names = topology_of(relation)
    leaf, tables = leaf_arrays(topology)
    plan = NumpyBackend().compile_plan(
        (leaf,),
        Leaf(index=0),
        generated.observed,
        Limits(max_states=None, max_work=None),
    )
    evaluator = PlanEvaluator(plan, tables, None)
    slots = _values(generated, names, False)
    ranking = PathRanking(evaluator, slots, REAL, (1,))
    found = [path_words(evaluator, path)[1] for path in ranking.ranked(4)]
    assert found == [(0,), (1,), (0,)]
    uses = [len(path_slots(evaluator, path)) for path in ranking.ranked(4)]
    assert uses == [3, 3, 4]
    assert ranking.ranked(4, distinct=True)[1].arcs == ranking.ranked(4)[1].arcs
    assert len(ranking.ranked(4, distinct=True)) == 2


def test_a_cycle_above_one_has_no_best_path() -> None:
    relation = primitive(
        [2, 2],
        1,
        [(0, 0, (None, 1), "loop"), (0, 1, (0, 0), "go")],
        [(0, "one")],
        [(1, "one")],
    )
    topology, names = topology_of(relation)
    leaf, tables = leaf_arrays(topology)
    plan = NumpyBackend().compile_plan(
        (leaf,), Leaf(index=0), ((0,), None), Limits(max_states=None, max_work=None)
    )
    evaluator = PlanEvaluator(plan, tables, None)
    values = {"loop": 1.5, "go": 0.5, "one": 1.0}
    slots = [values[name] for name in names]
    with pytest.raises(ValueError, match="weight above one"):
        PathRanking(evaluator, slots, REAL, (1,))
    # at weight exactly one the loop only lengthens a path, so the best
    # path takes it zero times and the ranking adds one loop per rank
    values["loop"] = 1.0
    ranking = PathRanking(evaluator, [values[name] for name in names], REAL, (1,))
    words = [path_words(evaluator, path)[1] for path in ranking.ranked(3)]
    assert words == [(0,), (1, 0), (1, 1, 0)]
    with pytest.raises(RelationLimitError, match="max_work"):
        ranking.ranked(50, max_work=10)


def _entries(found: tuple[PlanPath, ...] | tuple[RankedPath, ...]) -> int:
    """The queue entries the ranked paths need: one per distinct prefix.

    A path's entries are its arcs and then its final weight, and paths
    that share a prefix share the entries along it.
    """
    return len(
        {
            (*path.arcs, -1)[: index + 1]
            for path in found
            for index in range(len(path.arcs) + 1)
        }
    )


def test_the_search_takes_entries_only_for_the_ranked_paths() -> None:
    checked = 0
    for seed in SEEDS:
        generated = _generated(seed)
        evaluator, names = _evaluator(generated, "numpy")
        slots = _values(generated, names, False)
        free = tuple(t for t, word in enumerate(generated.observed) if word is None)
        ranking = PathRanking(evaluator, slots, REAL, free)
        found = ranking.ranked(K)
        if not found:
            continue
        entries = _entries(found)
        assert ranking.ranked(K, max_work=entries) == found
        with pytest.raises(RelationLimitError, match="max_work"):
            ranking.ranked(K, max_work=entries - 1)
        if not free:
            # the static bound of the fixed-word ranking covers the search
            words = tuple(word for word in generated.observed if word is not None)
            topology, _ = topology_of(generated.relation)
            walks = _PathWalks(topology, words, None, None, None)
            weights = torch.tensor(slots, dtype=torch.float64)
            fixed, _ = walks._ranking(weights, MARKOV)
            ranked = fixed.ranked(K)
            assert walks.ranking_work(K) >= _entries(ranked)
            assert fixed.ranked(K, max_work=_entries(ranked)) == ranked
        checked += 1
    assert checked > 100


@pytest.mark.parametrize("backend", BACKENDS)
def test_ranked_paths_agree_with_the_fixed_word_ranking(backend: str) -> None:
    compared = 0
    for seed in SEEDS:
        generated = _generated(seed)
        if any(word is None for word in generated.observed):
            continue
        words = tuple(word for word in generated.observed if word is not None)
        evaluator, names = _evaluator(generated, backend)
        topology, _ = topology_of(generated.relation)
        values = [generated.values[name] for name in names]
        walks = _PathWalks(topology, words, None, None, None)
        expected = walks.k_best(K, torch.tensor(values, dtype=torch.float64), MARKOV)
        ranking = PathRanking(evaluator, values, REAL, ())
        found = ranking.ranked(K)
        assert len(found) == len(expected), generated.source()
        weights = [
            _weight(Counter(path_slots(evaluator, path)), values, False)
            for path in found
        ]
        for weight, path in zip(weights, expected, strict=True):
            assert float(weight) == pytest.approx(float(path.weight), rel=1e-12)
        # where the weights are distinct, both rank the same arcs
        origin = evaluator.arc_origin
        for index, (weight, path) in enumerate(zip(weights, expected, strict=True)):
            if weights.count(weight) == 1 and (
                index + 1 == len(weights) or weights[index + 1] != weight
            ):
                arcs = tuple(
                    int(origin[arc]) for arc in found[index].arcs if origin[arc] >= 0
                )
                assert arcs == path.arc_ids, generated.source()
                compared += 1
    assert compared > 100


def _exact_law(generated: Case, names: tuple[str, ...]) -> dict[Outcome, Fraction]:
    """The exact probability of every (uses, words) record of a fully enumerated case."""
    index = {name: slot for slot, name in enumerate(names)}
    law: dict[Outcome, Fraction] = {}
    paths = Oracle().observe(
        generated.relation, generated.observed, [BOUND] * len(generated.observed)
    )
    for path in paths:
        dense = [0] * len(names)
        for name, count in path.uses:
            dense[index[name]] = count
        weight = Fraction(1)
        for name, count in path.uses:
            weight *= Fraction(generated.values[name]) ** count
        key = (tuple(dense), tuple(word for word in path.words))
        law[key] = law.get(key, Fraction(0)) + weight
    total = sum(law.values(), Fraction(0))
    return {key: value / total for key, value in law.items()}


@pytest.mark.parametrize("backend", BACKENDS)
def test_sampled_paths_follow_the_path_law(backend: str) -> None:
    tested = 0
    for seed in SEEDS:
        generated = _generated(seed)
        if any(word is None for word in generated.observed):
            continue
        evaluator, names = _evaluator(generated, backend)
        law = _exact_law(generated, names)
        if len(law) < 2:
            continue
        logs = torch.tensor(_values(generated, names, True), dtype=torch.float64)
        generator = torch.Generator().manual_seed(seed)
        sampler = PathSampler(evaluator, logs)
        draws = 4000
        observed: Counter[Outcome] = Counter()
        for _ in range(draws):
            path = sampler.draw(generator, None)
            dense = [0] * len(names)
            for slot in path_slots(evaluator, path):
                dense[slot] += 1
            key = (tuple(dense), path_words(evaluator, path))
            assert key in law, generated.source()
            observed[key] += 1
        keys = sorted(law)
        expected = np.array([float(law[key]) * draws for key in keys])
        counts = np.array([observed[key] for key in keys])
        statistic = float(((counts - expected) ** 2 / expected).sum())
        # one test per case at a pinned level; the cases are fixed by seed
        assert statistic < chi2.ppf(1 - 1e-4, len(keys) - 1), generated.source()
        tested += 1
    assert tested >= 10


def test_a_sampled_path_through_a_cycle_respects_max_steps() -> None:
    relation = primitive(
        [2, 2],
        1,
        [(0, 0, (None, 1), "loop"), (0, 1, (0, 0), "go")],
        [(0, "one")],
        [(1, "one")],
    )
    topology, names = topology_of(relation)
    leaf, tables = leaf_arrays(topology)
    plan = NumpyBackend().compile_plan(
        (leaf,), Leaf(index=0), ((0,), None), Limits(max_states=None, max_work=None)
    )
    evaluator = PlanEvaluator(plan, tables, None)
    values = {"loop": 0.9, "go": 0.1, "one": 1.0}
    logs = torch.tensor([log(values[name]) for name in names], dtype=torch.float64)
    generator = torch.Generator().manual_seed(3)
    sampler = PathSampler(evaluator, logs)
    lengths = [
        len(path_words(evaluator, sampler.draw(generator, None))[1]) - 1
        for _ in range(3000)
    ]
    # the number of loops is geometric: P(n) = 0.1 * 0.9 ** n, mean 9
    assert np.mean(lengths) == pytest.approx(9.0, rel=0.1)
    with pytest.raises(RelationLimitError, match="max_steps"):
        for _ in range(200):
            sampler.draw(generator, 2)
