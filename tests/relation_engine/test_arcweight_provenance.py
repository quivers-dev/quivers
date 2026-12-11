"""ArcWeight's provenance is read in its interchange schema and folded in its order.

A weight of a plan ArcWeight compiles is the left fold of its sources,
leaf by leaf, and within a leaf its arcs in path order before its final
weight. Quivers folds the same sources in the same order, so a weight it
computes from the leaves equals the weight ArcWeight computes, bit for
bit; a final weight a phi composition reaches through a failure arc
keeps that arc's factor. ArcWeight is optional, so the tests that compile
with it run wherever it is importable.
"""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest
import torch

from quivers.core.relations.engine import (
    LOG,
    LeafTables,
    Limits,
    MachineArrays,
    PlanEvaluator,
    StructuralPlan,
)
from quivers.core.relations.engine import arcweight_backend
from quivers.core.relations.engine.arcweight_backend import (
    ArcWeightBackend,
    arcweight_module,
    provenance_sources,
    translate_recipe,
)
from quivers.core.relations.engine.backend import Leaf, Operation
from quivers.core.relations.engine.interchange import SCHEMA_VERSION
from quivers.core.relations.engine.reference import components_in_order

needs_arcweight = pytest.mark.skipif(
    arcweight_module() is None, reason="the optional arcweight package is not installed"
)


def _leaf(rng: np.random.Generator, states: int) -> MachineArrays:
    """A random two-tape leaf over labels 1 and 2, with some epsilons.

    State 0 is final and loops on ``1:1``, so every composition of such
    leaves has arcs.
    """
    sources, targets, labels = [0], [0], [(1, 1)]
    for source in range(states):
        for _ in range(int(rng.integers(1, 4))):
            sources.append(source)
            targets.append(int(rng.integers(0, states)))
            labels.append((int(rng.integers(0, 3)), int(rng.integers(1, 3))))
    order = np.argsort(sources, kind="stable")
    sources_sorted = np.asarray(sources)[order]
    finals = np.zeros(states)
    finals[0] = 1.0
    finals[rng.choice(states, size=max(1, states // 2), replace=False)] = 1.0
    return MachineArrays(
        num_tapes=2,
        start=0,
        arc_offsets=np.searchsorted(sources_sorted, np.arange(states + 1)).astype(
            np.int64
        ),
        arc_targets=np.asarray(targets, dtype=np.int64)[order],
        arc_labels=np.asarray(labels, dtype=np.int64)[order].T.copy(),
        arc_weights=np.ones(len(sources)),
        final_weights=finals,
    )


def _tables(leaf: MachineArrays) -> LeafTables:
    """Slot ``a`` for arc ``a`` and ``A + q`` for the final mark of state ``q``."""
    arcs = leaf.num_arcs
    finals = np.where(
        leaf.final_weights != 0, arcs + np.arange(leaf.num_states), -1
    ).astype(np.int64)
    return LeafTables(
        arc_origin=np.arange(arcs, dtype=np.int64),
        arc_slot=np.arange(arcs, dtype=np.int64),
        final_slot=finals,
    )


def _weighted(aw: ModuleType, leaf: MachineArrays, log_weights: np.ndarray):
    """The leaf as a log-semiring ArcWeight machine carrying the slot weights."""
    arcs = leaf.num_arcs
    finals = np.where(
        leaf.final_weights != 0, -log_weights[arcs : arcs + leaf.num_states], np.inf
    )
    return aw.MultiTapeFst.from_arrays(
        aw.MachineArrays.from_numpy(
            "log",
            start=int(leaf.start),
            final_weights=np.ascontiguousarray(finals),
            arc_weights=np.ascontiguousarray(-log_weights[:arcs]),
            arc_offsets=np.ascontiguousarray(leaf.arc_offsets),
            arc_targets=np.ascontiguousarray(leaf.arc_targets),
            arc_labels=np.ascontiguousarray(leaf.arc_labels),
            schema_version=leaf.schema_version,
        )
    )


def _compose(*operands: Leaf | Operation) -> Operation:
    return Operation(name="compose", operands=operands)


_RECIPES = {
    "flat": _compose(Leaf(index=0), Leaf(index=1), Leaf(index=2)),
    "left nested": _compose(_compose(Leaf(index=0), Leaf(index=1)), Leaf(index=2)),
    "right nested": _compose(Leaf(index=0), _compose(Leaf(index=1), Leaf(index=2))),
    "left nested, depth 3": _compose(
        _compose(_compose(Leaf(index=0), Leaf(index=1)), Leaf(index=2)), Leaf(index=3)
    ),
    "right nested, depth 3": _compose(
        Leaf(index=0), _compose(Leaf(index=1), _compose(Leaf(index=2), Leaf(index=3)))
    ),
    "balanced, depth 2": _compose(
        _compose(Leaf(index=0), Leaf(index=1)), _compose(Leaf(index=2), Leaf(index=3))
    ),
}


def _leaf_count(recipe: Leaf | Operation) -> int:
    """The number of leaves a recipe reads: one more than its largest index."""
    if isinstance(recipe, Leaf):
        return recipe.index + 1
    return max(_leaf_count(operand) for operand in recipe.operands)


@needs_arcweight
@pytest.mark.parametrize("shape", sorted(_RECIPES))
@pytest.mark.parametrize("seed", range(40))
def test_a_log_composition_folds_as_arcweight_does(seed, shape):
    aw = arcweight_module()
    assert aw is not None
    rng = np.random.default_rng(seed)
    recipe = _RECIPES[shape]
    leaves = tuple(
        _leaf(rng, int(rng.integers(2, 4))) for _ in range(_leaf_count(recipe))
    )
    observation = (None, None)
    plan = ArcWeightBackend().compile_recipe(
        leaves, recipe, observation, Limits(max_states=None, max_work=None)
    )
    assert plan.machine.num_arcs > 0
    sizes = [leaf.num_arcs + leaf.num_states for leaf in leaves]
    bases = np.concatenate(([0], np.cumsum(sizes)))
    # log weights with full mantissas, so the order of a sum shows in its bits
    log_weights = rng.uniform(-3.0, -0.01, int(bases[-1]))
    assert plan.occurrences is not None
    tables = tuple(
        (_tables(leaves[leaf]), bases[leaf] + np.arange(sizes[leaf], dtype=np.int64))
        for leaf in plan.occurrences
    )
    evaluator = PlanEvaluator(plan, tables, None, slot_count=int(bases[-1]))
    slots = torch.as_tensor(log_weights)
    arcs = evaluator.arc_weights(slots, None, LOG).numpy()
    finals = evaluator.final_weights(slots, LOG).numpy()

    inputs = [
        _weighted(aw, leaf, log_weights[bases[i] : bases[i + 1]])
        for i, leaf in enumerate(leaves)
    ]
    weighted = aw.compile_plan(
        inputs,
        translate_recipe(aw, leaves, recipe),
        observation=[None, None],
        filter="sequence",
    ).machine.to_arrays()
    # the same machine, now carrying ArcWeight's own products
    assert np.array_equal(weighted.arc_offsets, plan.machine.arc_offsets)
    assert np.array_equal(weighted.arc_targets, plan.machine.arc_targets)
    assert np.array_equal(weighted.arc_labels, plan.machine.arc_labels)
    expected_arcs = -np.asarray(weighted.arc_weights)
    expected_finals = -np.asarray(weighted.final_weights)[evaluator.final_state.numpy()]
    # equal bit for bit, not within a tolerance
    assert np.array_equal(arcs, expected_arcs), (arcs - expected_arcs).tolist()
    assert np.array_equal(finals, expected_finals), (finals - expected_finals).tolist()


@needs_arcweight
def test_a_phi_final_weight_keeps_the_failure_arc_factor():
    aw = arcweight_module()
    assert aw is not None
    # model state 1 is not final; it falls back to state 0 over a failure
    # arc whose weight multiplies into the final weight reached through it
    lm = aw.Fst("log")
    lm.add_states(2)
    lm.start = 1
    lm.set_final(0, 0.3711)
    lm.add_arc(1, 1, 1, 0.2093, 1)
    lm.add_arc(1, 9, 0, 0.6931, 0)
    w = aw.Fst("log")
    w.add_states(2)
    w.start = 0
    w.set_final(1, 0.0)
    w.add_arc(0, 1, 1, 0.1177, 1)
    composed, prov = aw.compose_with_provenance(w, lm, special=aw.SpecialMatcher.phi(9))
    arc_rows, final_rows = provenance_sources(prov)
    assert 0 in final_rows.kinds.tolist(), "no final weight passed a failure arc"

    out = composed.to_arrays()
    leaf_arrays = (w.to_arrays(), lm.to_arrays())
    count = int(out.num_states)
    targets = np.asarray(out.arc_targets, dtype=np.int64)
    offsets = np.asarray(out.arc_offsets, dtype=np.int64)
    sources = np.repeat(np.arange(count, dtype=np.int64), np.diff(offsets))
    out_finals = np.asarray(out.final_weights)
    machine = MachineArrays(
        num_tapes=2,
        start=int(out.start),
        arc_offsets=offsets,
        arc_targets=targets,
        arc_labels=np.asarray(out.arc_labels, dtype=np.int64),
        arc_weights=np.ones(len(targets)),
        final_weights=np.isfinite(out_finals).astype(np.float64),
    )
    components, cyclic = components_in_order(count, sources, targets)
    plan = StructuralPlan(
        machine=machine,
        num_leaves=2,
        num_nodes=0,
        state_leaves=np.asarray(prov.state_leaves, dtype=np.int64).reshape(count, 2),
        state_filters=np.zeros((count, 0), dtype=np.int64),
        arc_source_offsets=arc_rows.offsets,
        arc_source_kinds=arc_rows.kinds,
        arc_source_indices=arc_rows.indices,
        final_source_offsets=final_rows.offsets,
        final_source_kinds=final_rows.kinds,
        final_source_indices=final_rows.indices,
        components=components,
        component_cyclic=cyclic,
        visited_states=count,
        examined_arcs=len(targets),
        occurrences=(0, 1),
    )
    sizes = [int(a.num_arcs) + int(a.num_states) for a in leaf_arrays]
    bases = np.concatenate(([0], np.cumsum(sizes)))
    log_weights = np.concatenate(
        [
            -np.concatenate((np.asarray(a.arc_weights), np.asarray(a.final_weights)))
            for a in leaf_arrays
        ]
    )
    tables = tuple(
        (
            LeafTables(
                arc_origin=np.arange(int(a.num_arcs), dtype=np.int64),
                arc_slot=np.arange(int(a.num_arcs), dtype=np.int64),
                final_slot=int(a.num_arcs)
                + np.arange(int(a.num_states), dtype=np.int64),
            ),
            bases[i] + np.arange(sizes[i], dtype=np.int64),
        )
        for i, a in enumerate(leaf_arrays)
    )
    evaluator = PlanEvaluator(plan, tables, None, slot_count=int(bases[-1]))
    slots = torch.as_tensor(log_weights)
    finals = evaluator.final_weights(slots, LOG).numpy()
    expected = -out_finals[evaluator.final_state.numpy()]
    assert np.array_equal(finals, expected), (finals, expected)
    arcs = evaluator.arc_weights(slots, None, LOG).numpy()
    assert np.array_equal(arcs, -np.asarray(out.arc_weights))
    # the final weight reached through the failure arc is its weight times
    # the fallback state's final weight
    assert -0.6931 - 0.3711 in finals.tolist()


def _module(**attributes: int) -> ModuleType:
    module = ModuleType("arcweight")
    for name, value in attributes.items():
        setattr(module, name, value)
    return module


@pytest.mark.parametrize("version", [1, 3])
def test_an_arcweight_of_another_schema_is_refused_by_name(monkeypatch, version):
    monkeypatch.setattr(
        arcweight_backend,
        "import_module",
        lambda name: _module(ARRAY_SCHEMA_VERSION=version),
    )
    with pytest.raises(
        ImportError,
        match=f"writes interchange schema {version}; the ArcWeight backend reads "
        f"schema {SCHEMA_VERSION}",
    ):
        arcweight_module()


def test_an_arcweight_without_a_schema_is_refused(monkeypatch):
    monkeypatch.setattr(arcweight_backend, "import_module", lambda name: _module())
    with pytest.raises(ImportError, match="declares no interchange schema"):
        arcweight_module()
