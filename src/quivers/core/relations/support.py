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
    """Give each live arc and boundary unit weight.

    Parameters
    ----------
    relation : RationalRelation
        A bound primitive relation.
    dead : frozenset of int
        Slots whose weights equal the algebra's zero.
    like : torch.Tensor
        A reference for the weight tensor's dtype and device.

    Returns
    -------
    RationalRelation
        The primitive with zero-weight arcs and boundaries removed.
    """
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
    """Determinize the accepting walks of an already live one-tape topology.

    Parameters
    ----------
    topology : RelationTopology
        The operand after removing zero-weight arcs and boundaries.
    max_states, max_work : int
        Limits on states and on the work of traversing arcs and subsets.

    Returns
    -------
    RelationTopology
        The epsilon-free acceptor, with one slot for the unit weight.

    Raises
    ------
    ValueError
        The operand has more or fewer than one tape.
    RelationLimitError
        The input or subset construction exceeds a limit.
    """
    _validate_limits(max_states, max_work)
    if len(topology.tapes) != 1:
        raise ValueError("support requires a one-tape relation")
    if topology.n_states > max_states:
        raise RelationLimitError("support input exceeds max_states")
    work = len(topology.arcs) + len(topology.initial) + len(topology.final)
    if work > max_work:
        raise RelationLimitError("support exceeds max_work")

    def charge(amount: int) -> None:
        """Count work against the construction limit.

        Parameters
        ----------
        amount : int
            The number of additional records or states visited.

        Raises
        ------
        RelationLimitError
            The cumulative work exceeds the limit.
        """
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
        """Close a subset under epsilon transitions.

        Parameters
        ----------
        states : set of int
            The initial subset, extended in place.

        Returns
        -------
        frozenset of int
            All states reachable without reading a symbol.
        """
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

    The result accepts a word exactly when some accepting walk spells it
    with nonzero initial, arc, and final factors. The construction reads
    the operand's weights once. Rebuild the support if the set of zero
    weights changes.

    Parameters
    ----------
    relation : RationalRelation
        A one-tape relation over Markov or LogProb.
    max_states : int
        The state limit for the operand and the deterministic acceptor.
    max_work : int
        The work limit for reading the operand and constructing subsets.

    Returns
    -------
    RationalRelation
        An acceptor in the same algebra with one path of unit weight
        for each word in the support. The tape and its orientation are
        unchanged.

    Raises
    ------
    TypeError
        The relation uses another algebra.
    ValueError
        The relation has more or fewer than one tape or a limit is invalid.
    RelationLimitError
        The input or subset construction exceeds a limit.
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
    """Bind the single slot of a support topology.

    Parameters
    ----------
    topology : RelationTopology
        A topology whose arcs and boundaries all use slot zero.
    algebra : Semiring
        The operand's algebra.
    like : torch.Tensor
        A reference for the weight tensor's dtype and device.

    Returns
    -------
    RationalRelation
        A relation whose only weight is the multiplicative identity.
    """
    return RationalRelation(topology, algebra.unit_like((1,), like), algebra=algebra)


__all__ = ["positive_support"]
