"""Deterministic support of a one-tape weighted rational relation."""

from __future__ import annotations

from collections import defaultdict, deque

import torch

from quivers.core.algebras import LOG_PROB, MARKOV, Semiring
from quivers.core.relations import RationalRelation
from quivers.core.relations.queries import RelationLimitError, _validate_limits
from quivers.core.relations.topology import Arc, Boundary, RelationTopology

_UNIT_SLOT = ("support_unit",)


def _live_unit_relation(
    relation: RationalRelation, dead: frozenset[int], like: torch.Tensor
) -> RationalRelation:
    """Replace the live occurrences of each primitive by unit occurrences."""
    topology = relation.topology
    live = topology.with_(
        arcs=tuple(
            arc.with_(weight=0) for arc in topology.arcs if arc.weight not in dead
        ),
        initial=tuple(
            mark.with_(weight=0) for mark in topology.initial if mark.weight not in dead
        ),
        final=tuple(
            mark.with_(weight=0) for mark in topology.final if mark.weight not in dead
        ),
        weight_names=_UNIT_SLOT,
    )
    return _unit_relation(live, relation.algebra, like)


def _support_topology(
    topology: RelationTopology, *, max_states: int, max_work: int
) -> RelationTopology:
    """Determinize the accepting walks of an already live one-tape topology."""
    _validate_limits(max_states, max_work)
    if len(topology.tapes) != 1:
        raise ValueError("support requires a one-tape relation")
    if topology.n_states > max_states:
        raise RelationLimitError("support input exceeds max_states")
    work = len(topology.arcs) + len(topology.initial) + len(topology.final)
    if work > max_work:
        raise RelationLimitError("support exceeds max_work")

    def charge(amount: int) -> None:
        nonlocal work
        work += amount
        if work > max_work:
            raise RelationLimitError("support exceeds max_work")

    epsilon: dict[int, list[int]] = defaultdict(list)
    outgoing: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for arc in topology.arcs:
        (label,) = arc.labels
        if label is None:
            epsilon[arc.source].append(arc.target)
        else:
            outgoing[arc.source].append((label, arc.target))

    def closure(states: set[int]) -> frozenset[int]:
        agenda = list(states)
        while agenda:
            state = agenda.pop()
            edges = epsilon.get(state, ())
            charge(1 + len(edges))
            for target in edges:
                if target not in states:
                    states.add(target)
                    agenda.append(target)
        return frozenset(states)

    first = closure({mark.state for mark in topology.initial})
    ids = {first: 0}
    agenda = deque([first] if first else [])
    finals = {mark.state for mark in topology.final}
    result_finals: list[Boundary] = []
    arcs: list[Arc] = []
    while agenda:
        subset = agenda.popleft()
        source = ids[subset]
        charge(len(subset))
        if subset & finals:
            result_finals.append(Boundary(state=source, weight=0))
        by_label: dict[int, set[int]] = defaultdict(set)
        for state in subset:
            edges = outgoing.get(state, ())
            charge(len(edges))
            for label, target in edges:
                by_label[label].add(target)
        for label, targets in sorted(by_label.items()):
            charge(1)
            target_subset = closure(targets)
            if target_subset not in ids:
                if len(ids) == max_states:
                    raise RelationLimitError("support exceeds max_states")
                ids[target_subset] = len(ids)
                agenda.append(target_subset)
            arcs.append(
                Arc(
                    source=source,
                    target=ids[target_subset],
                    labels=(label,),
                    weight=0,
                )
            )
    return RelationTopology(
        tapes=topology.tapes,
        input_tapes=topology.input_tapes,
        n_states=len(ids),
        arcs=tuple(arcs),
        initial=(Boundary(state=0, weight=0),) if first else (),
        final=tuple(result_finals),
        weight_names=_UNIT_SLOT,
    )


def positive_support(
    relation: RationalRelation, *, max_states: int, max_work: int
) -> RationalRelation:
    """Return a deterministic unit-weight acceptor of the relation's support.

    The operand is one tape over Markov or LogProb. The result reads the
    operand's weights once. It accepts a word exactly when some accepting
    walk spells it with nonzero initial, arc, and final factors. A later
    change to a weight requires rebuilding the support.
    """
    _validate_limits(max_states, max_work)
    if len(relation.topology.tapes) != 1:
        raise ValueError("support requires a one-tape relation")
    if relation.algebra not in (MARKOV, LOG_PROB):
        raise TypeError("support requires the Markov or LogProb algebra")
    topology = relation.topology
    if topology.n_states > max_states:
        raise RelationLimitError("support input exceeds max_states")
    if len(topology.arcs) + len(topology.initial) + len(topology.final) > max_work:
        raise RelationLimitError("support exceeds max_work")
    weights = relation._weights().detach()
    dead = frozenset((weights == relation.algebra.zero).nonzero().flatten().tolist())
    live = _live_unit_relation(relation, dead, weights)
    topology = _support_topology(
        live.topology, max_states=max_states, max_work=max_work
    )
    return _unit_relation(topology, relation.algebra, weights)


def _unit_relation(
    topology: RelationTopology, algebra: Semiring, like: torch.Tensor
) -> RationalRelation:
    return RationalRelation(topology, algebra.unit_like((1,), like), algebra=algebra)


__all__ = ["positive_support"]
