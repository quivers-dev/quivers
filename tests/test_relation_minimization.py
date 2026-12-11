"""Independent finite-language and residual-series oracles for minimization."""

from fractions import Fraction
from itertools import product
from random import Random
from struct import pack

import pytest
import torch

from quivers import FinSet, StringSet
from quivers.core.algebras import MARKOV
from quivers.core.relations import (
    Arc,
    Boundary,
    RationalRelation,
    RelationTopology,
    minimize_static_acceptor,
)


def _machine(first=0.25, second=0.5, *, trainable=False):
    alphabet = StringSet(alphabet=FinSet(name="ABC", cardinality=3))
    topology = RelationTopology(
        tapes=(alphabet,),
        input_tapes=0,
        n_states=1 << 30,
        arcs=(
            Arc(source=0, target=1, labels=(0,), weight=0),
            Arc(source=0, target=2, labels=(1,), weight=1),
            Arc(source=1, target=3, labels=(2,), weight=2),
            Arc(source=2, target=3, labels=(2,), weight=3),
        ),
        initial=(Boundary(state=0, weight=4),),
        final=(
            Boundary(state=1, weight=2),
            Boundary(state=2, weight=3),
            Boundary(state=3, weight=4),
        ),
        weight_names=("a", "b", "left", "right", "unit"),
    )
    values = torch.tensor([0.25, 0.5, first, second, 1.0], dtype=torch.float64)
    weights = torch.nn.Parameter(values) if trainable else values
    return RationalRelation(topology, weights, algebra=MARKOV), weights


def _language(relation):
    """Enumerate every nonzero accepted word in the acyclic test topology."""
    topology = relation.topology
    values = list(map(Fraction, relation.module()().tolist()))
    accepted = {}
    pending = [
        (mark.state, (), values[mark.weight])
        for mark in topology.initial
        if values[mark.weight]
    ]
    while pending:
        state, word, weight = pending.pop()
        for mark in topology.final:
            if mark.state == state and values[mark.weight]:
                accepted[word] = weight * values[mark.weight]
        for arc in topology.arcs:
            if arc.source == state and values[arc.weight]:
                pending.append(
                    (arc.target, word + arc.labels, weight * values[arc.weight])
                )
    return accepted


def _minimum_state_count(language):
    # A single deterministic state can serve two positive prefixes exactly
    # when their restrictions to suffixes differ by a multiplicative scale.
    # Normalize independently by total mass and compare explicit word maps.
    prefixes = {word[:i] for word in language for i in range(len(word) + 1)}
    classes = set()
    for prefix in prefixes:
        residual = {
            word[len(prefix) :]: value
            for word, value in language.items()
            if word[: len(prefix)] == prefix
        }
        total = sum(residual.values())
        classes.add(
            frozenset((word, weight / total) for word, weight in residual.items())
        )
    return len(classes)


def test_proportional_residuals_reduce_even_with_nondyadic_ratios():
    source, weights = _machine(first=0.375, second=0.625)
    reduced = minimize_static_acceptor(source)
    assert reduced.topology.n_states == 3
    assert reduced.topology.initial == (Boundary(state=2, weight=0),)
    assert reduced.topology.final == (
        Boundary(state=0, weight=1),
        Boundary(state=1, weight=1),
    )
    assert reduced.topology.arcs == (
        Arc(source=1, target=0, labels=(2,), weight=1),
        Arc(source=2, target=1, labels=(0,), weight=2),
        Arc(source=2, target=1, labels=(1,), weight=3),
    )
    assert bytes(reduced.module()().view(torch.uint8).tolist()) == pack(
        "=4d", 1 / 32, 1, 3, 10
    )
    expected = {
        (0,): Fraction(3, 32),
        (1,): Fraction(5, 16),
        (0, 2): Fraction(3, 32),
        (1, 2): Fraction(5, 16),
    }
    for n in range(3):
        for word in product(range(3), repeat=n):
            assert reduced.weight((word,)).item() == expected.get(word, 0)
    weights[2] = 0.5
    assert source.weight(((0,),)).item() == Fraction(1, 8)
    assert reduced.weight(((0,),)).item() == Fraction(3, 32)


def test_random_dags_preserve_explicit_rational_series_and_have_minimum_width():
    rng = Random(31509)
    alphabet = StringSet(alphabet=FinSet(name="ab", cardinality=2))
    values = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    for size in range(1, 8):
        for _ in range(16):
            topology = RelationTopology(
                tapes=(alphabet,),
                input_tapes=0,
                n_states=size,
                arcs=tuple(
                    Arc(
                        source=state,
                        target=rng.randrange(state + 1, size),
                        labels=(label,),
                        weight=rng.randrange(5),
                    )
                    for state in range(size - 1)
                    for label in range(2)
                    if rng.random() < 0.8
                ),
                initial=(Boundary(state=0, weight=rng.randrange(5)),),
                final=tuple(
                    Boundary(state=state, weight=rng.randrange(5))
                    for state in range(size)
                ),
                weight_names=("zero", "quarter", "half", "three-quarters", "one"),
            )
            source = RationalRelation(topology, values, algebra=MARKOV)
            oracle = _language(source)
            reduced = minimize_static_acceptor(source)
            assert _language(reduced) == oracle
            assert reduced.topology.n_states == _minimum_state_count(oracle)


def test_static_quotient_refuses_unrepresentable_coefficients_and_trainable_weights():
    base, _ = _machine()
    topology = base.topology.with_(
        arcs=(Arc(source=0, target=1, labels=(0,), weight=0),),
        initial=(Boundary(state=0, weight=0),),
        final=(Boundary(state=1, weight=1),),
        weight_names=("one-neighbor", "one"),
    )
    values = torch.tensor([1.0 + 2.0**-52, 1.0], dtype=torch.float64)
    rounded = RationalRelation(topology, values, algebra=MARKOV)
    with pytest.raises(ValueError, match="exactly representable"):
        minimize_static_acceptor(rounded)
    trainable, _ = _machine(trainable=True)
    with pytest.raises(TypeError, match="nontrainable"):
        minimize_static_acceptor(trainable)


def test_only_productive_positive_cycles_are_refused():
    base, weights = _machine()
    cyclic = base.topology.with_(
        arcs=base.topology.arcs + (Arc(source=3, target=3, labels=(0,), weight=0),)
    )
    with pytest.raises(ValueError, match="acyclic productive support"):
        minimize_static_acceptor(RationalRelation(cyclic, weights, algebra=MARKOV))
    new_weights = torch.cat((weights, weights.new_zeros(1)))
    nonproductive = base.topology.with_(
        arcs=base.topology.arcs
        + (
            Arc(source=3, target=3, labels=(0,), weight=5),
            Arc(source=4, target=4, labels=(0,), weight=0),
        ),
        weight_names=(*base.topology.weight_names, "zero"),
    )
    source = RationalRelation(nonproductive, new_weights, algebra=MARKOV)
    assert _language(minimize_static_acceptor(source)) == _language(source)


@pytest.mark.parametrize(
    "extra",
    [
        Arc(source=0, target=2, labels=(0,), weight=0),
        Arc(source=0, target=2, labels=(None,), weight=0),
    ],
)
def test_ambiguous_symbols_and_epsilons_are_refused(extra):
    base, _ = _machine()
    illegal = base.topology.with_(arcs=base.topology.arcs + (extra,))
    with pytest.raises(ValueError, match="epsilon-free deterministic"):
        minimize_static_acceptor(
            RationalRelation(illegal, base.module(), algebra=MARKOV)
        )
