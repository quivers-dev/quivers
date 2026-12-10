"""Shared preparation of generated machines for the engine tests."""

from __future__ import annotations

from math import log

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.core.objects import FinSet, StringSet
from quivers.core.relations import Arc, Boundary, RelationTopology
from quivers.core.relations.engine import LeafTables, MachineArrays, leaf_arrays
from quivers.core.relations.engine.lattice import LatticeMachine, lattice_machine
from tests.oracles.relation_paths import Relation, Word
from tests.oracles.relation_random import Case


class Prepared(ValueModel):
    """A generated machine as a topology, a leaf, and log slot weights."""

    topology: RelationTopology = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    leaf: MachineArrays = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tables: LeafTables = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    log_slots: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    arc_order: tuple[int, ...]

    def lattice(self, observed: tuple[Word | None, ...]) -> LatticeMachine | None:
        tapes = tuple(tape for tape, word in enumerate(observed) if word is not None)
        return lattice_machine(
            self.leaf,
            self.tables.arc_slot,
            self.tables.final_slot,
            tapes,
            tuple(self.topology.tapes[tape].alphabet.cardinality for tape in tapes),
        )


def topology_of(relation: Relation) -> tuple[RelationTopology, tuple[str, ...]]:
    """The topology of a primitive in oracle form, with its slot names."""
    names = tuple(
        dict.fromkeys(
            [name for _, name in relation.initial]
            + [arc[3] for arc in relation.arcs]
            + [name for _, name in relation.final]
        )
    )
    slot = {name: index for index, name in enumerate(names)}
    states = 1 + max(
        [0]
        + [max(s, t) for s, t, _, _ in relation.arcs]
        + [s for s, _ in (*relation.initial, *relation.final)]
    )
    topology = RelationTopology(
        tapes=tuple(
            StringSet(alphabet=FinSet(name=f"T{tape}", cardinality=size))
            for tape, size in enumerate(relation.alphabets)
        ),
        input_tapes=relation.inputs,
        n_states=states,
        arcs=tuple(
            Arc(source=source, target=target, labels=labels, weight=slot[name])
            for source, target, labels, name in relation.arcs
        ),
        initial=tuple(
            Boundary(state=state, weight=slot[name]) for state, name in relation.initial
        ),
        final=tuple(
            Boundary(state=state, weight=slot[name]) for state, name in relation.final
        ),
        weight_names=names,
    )
    return topology, names


def prepared(generated: Case) -> Prepared:
    """Prepare a generated case for the engine."""
    topology, names = topology_of(generated.relation)
    leaf, tables = leaf_arrays(topology)
    log_slots = torch.tensor(
        [log(generated.values[name]) for name in names], dtype=torch.float64
    )
    return Prepared(
        topology=topology,
        leaf=leaf,
        tables=tables,
        log_slots=log_slots,
        arc_order=tuple(range(len(generated.relation.arcs))),
    )


def erased(topology: RelationTopology, observed: tuple[Word | None, ...]):
    """The topology with the labels of unobserved tapes set to epsilon."""
    return topology.with_(
        arcs=tuple(
            arc.with_(
                labels=tuple(
                    None if observed[tape] is None else label
                    for tape, label in enumerate(arc.labels)
                ),
            )
            for arc in topology.arcs
        ),
    )
