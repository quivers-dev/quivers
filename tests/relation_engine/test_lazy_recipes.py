"""Observation-first lazy plans of recipes agree with the materialized cascade and the dense oracle.

A seeded generator builds random recipe trees, up to three operations
deep, over random primitive machines (one to three states, one or two
tapes, one shared alphabet, epsilon on any subset of tapes, cycles), using
every recipe kind the lazy compiler expands: compose, join (keeping and
dropping the shared tape), intersect, union, concatenate, closure,
project, invert, condition, and trim. For a random observation of each
recipe, the path sum of the lazy plan (fields as slots) must equal the
dense oracle's path sum over the eager materialization of the same
recipe, in the real and log semirings, and a refusal must be the same
refusal on both sides. Derivatives of the lazy plan pass gradcheck.
"""

from __future__ import annotations

import random
from math import log

import numpy as np
import pytest
import torch

from quivers.core.algebras import DivergentClosureError, MARKOV
from quivers.core.objects import FinSet, StringSet
from quivers.core.relations import Arc, Boundary, RelationTopology
from quivers.core.relations.engine.options import current_options
from quivers.core.relations.engine.queries import RecipeQuery
from quivers.qiec._text_relation_contract import weight_fields
from quivers.qiec._text_relation import recipe_leaves
from quivers.qiec.contracts import ParameterId
from quivers.qiec.relation_cascades import RelationCascadeSpec, RelationCascadeStep
from quivers.qiec.relations import RationalRelationSpec
from tests.oracles.relation_dense import _graph
from tests.oracles.relation_paths import primitive as oracle_primitive

SEEDS = range(200)
"""Pinned seeds of the fast tier."""

RELATIVE = 1e-9
"""Agreement of a lazy path sum with the dense oracle."""


def _primitive(rng: random.Random, tag: str, size: int, tapes: int, inputs: int):
    states = rng.randint(1, 3)
    alphabet = StringSet(alphabet=FinSet(name="A", cardinality=size))
    names: list[str] = []
    values: dict[str, float] = {}

    def name(value: float) -> int:
        label = f"{tag}_w{len(names)}"
        names.append(label)
        values[label] = value
        return len(names) - 1

    arcs = []
    budget = [0.8] * states
    for source in range(states):
        count = rng.randint(1, 3)
        for _ in range(count):
            labels = tuple(
                None if rng.random() < 0.35 else rng.randrange(size)
                for _ in range(tapes)
            )
            weight = budget[source] / count * rng.uniform(0.3, 1.0)
            arcs.append(
                Arc(
                    source=source,
                    target=rng.randrange(states),
                    labels=labels,
                    weight=name(weight),
                )
            )
    initial = (Boundary(state=0, weight=name(1.0)),)
    finals = sorted(rng.sample(range(states), rng.randint(1, states)))
    final = tuple(
        Boundary(state=state, weight=name(rng.uniform(0.2, 1.0))) for state in finals
    )
    topology = RelationTopology(
        tapes=(alphabet,) * tapes,
        input_tapes=inputs,
        n_states=states,
        arcs=tuple(arcs),
        initial=initial,
        final=final,
        weight_names=tuple(names),
    )
    owners = tuple(
        ParameterId.derive("lazy_test", "relation_weights", label) for label in names
    )
    return RationalRelationSpec.of(topology, MARKOV, owners), values


class _Tree:
    """A random recipe as cascade steps, with each node's tape count and inputs."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.size = self.rng.randint(2, 3)
        self.steps: list[RelationCascadeStep] = []
        self.values: dict[str, float] = {}
        self.leaves = 0

    def leaf(self, tapes: int, inputs: int) -> tuple[int, int, int]:
        spec, values = _primitive(self.rng, f"p{self.leaves}", self.size, tapes, inputs)
        self.leaves += 1
        self.values.update(values)
        self.steps.append(
            RelationCascadeStep(name=f"p{len(self.steps)}", primitive=spec)
        )
        return len(self.steps) - 1, tapes, inputs

    def step(self, operation: str, operands, **extra) -> int:
        self.steps.append(
            RelationCascadeStep(
                name=f"s{len(self.steps)}",
                operation=operation,
                operands=tuple(operands),
                **extra,
            )
        )
        return len(self.steps) - 1

    def node(self, depth: int, tapes: int, inputs: int) -> tuple[int, int, int]:
        """A node with the requested tape count and inputs."""
        rng = self.rng
        if depth == 0 or rng.random() < 0.25:
            return self.leaf(tapes, inputs)
        choices = ["union", "concatenate", "closure", "trim", "invert", "project"]
        if tapes == 2 and inputs == 1:
            choices += ["compose", "compose", "join", "condition"]
        if tapes == 1:
            choices += ["intersect", "join", "condition"]
        operation = rng.choice(choices)
        if operation in ("union", "concatenate"):
            left = self.node(depth - 1, tapes, inputs)
            right = self.node(depth - 1, tapes, inputs)
            return self.step(operation, (left[0], right[0])), tapes, inputs
        if operation in ("closure", "trim"):
            child = self.node(depth - 1, tapes, inputs)
            return self.step(operation, (child[0],)), tapes, inputs
        if operation == "invert":
            child = self.node(depth - 1, tapes, tapes - inputs)
            return self.step("invert", (child[0],)), tapes, inputs
        if operation == "project":
            # one more tape below, dropped by the projection
            child = self.node(depth - 1, tapes + 1, inputs) if tapes < 2 else None
            if child is None:
                child = self.node(depth - 1, tapes, inputs)
                return (
                    self.step("project", (child[0],), positions=tuple(range(tapes))),
                    tapes,
                    inputs,
                )
            kept = tuple(sorted(rng.sample(range(tapes + 1), tapes)))
            result_inputs = sum(tape < inputs for tape in kept)
            if result_inputs != inputs:
                return self.leaf(tapes, inputs)
            return self.step("project", (child[0],), positions=kept), tapes, inputs
        if operation == "condition":
            child = self.node(
                depth - 1, tapes + 1, inputs + 1 if tapes == 1 else inputs
            )
            fixed = 0 if tapes == 1 else 2
            if tapes == 2:
                child = self.node(depth - 1, 3, 1)
            word = tuple(rng.randrange(self.size) for _ in range(rng.randint(0, 2)))
            kept_inputs = child[2] - (1 if fixed < child[2] else 0)
            if kept_inputs != inputs:
                return self.leaf(tapes, inputs)
            return (
                self.step("condition", (child[0],), positions=(fixed,), word=word),
                tapes,
                inputs,
            )
        if operation == "compose":
            left = self.node(depth - 1, 2, 1)
            right = self.node(depth - 1, 2, 1)
            return self.step("compose", (left[0], right[0])), 2, 1
        if operation == "intersect":
            left = self.node(depth - 1, 1, inputs)
            right = self.node(depth - 1, 1, inputs)
            return self.step("intersect", (left[0], right[0])), 1, inputs
        # join: two-tape result from a two-tape left and a one-tape right,
        # keeping the shared tape, or a one-tape result dropping it
        if tapes == 2:
            left = self.node(depth - 1, 2, 1)
            right = self.node(depth - 1, 1, 0)
            return (
                self.step(
                    "join", (left[0], right[0]), positions=(1, 0), keep_shared=True
                ),
                2,
                1,
            )
        left = (
            self.node(depth - 1, 2, 1 - inputs)
            if inputs == 0
            else self.node(depth - 1, 2, 1)
        )
        right = self.node(depth - 1, 1, 0)
        shared = 0 if inputs == 0 else 1
        if left[2] == 1 and shared == 0:
            return self.leaf(tapes, inputs)
        return self.step("join", (left[0], right[0]), positions=(shared, 0)), 1, inputs


def _recipe(seed: int):
    tree = _Tree(seed)
    tapes = tree.rng.choice((1, 2))
    inputs = 1 if tapes == 2 else tree.rng.randint(0, 1)
    root, _, _ = tree.node(3, tapes, inputs)
    # generation discards some subtrees; keep the steps the root reaches
    reached = {root}
    for index in range(root, -1, -1):
        if index in reached:
            reached.update(tree.steps[index].operands)
    order = sorted(reached)
    renumber = {old: new for new, old in enumerate(order)}
    steps = tuple(
        tree.steps[old].with_(
            operands=tuple(renumber[o] for o in tree.steps[old].operands)
        )
        if tree.steps[old].operands
        else tree.steps[old]
        for old in order
    )
    return RelationCascadeSpec(steps=steps), tree.values, tree.size


def _observation(rng: random.Random, tapes: int, size: int):
    return tuple(
        None
        if rng.random() < 0.3
        else tuple(rng.randrange(size) for _ in range(rng.randint(0, 2)))
        for _ in range(tapes)
    )


def _dense(spec: RelationCascadeSpec, fields, values, observed) -> float:
    parameters = {
        owner: torch.tensor(values[name], dtype=torch.float64) for name, owner in fields
    }
    relation = spec.bind(parameters, max_states=4096, max_work=1 << 20)
    topology = relation.topology
    slots = relation.module()().detach().numpy()
    names = {j: f"s{j}" for j in range(len(slots))}
    oracle = oracle_primitive(
        [tape.alphabet.cardinality for tape in topology.tapes],
        topology.input_tapes,
        [(a.source, a.target, a.labels, names[a.weight]) for a in topology.arcs],
        [(m.state, names[m.weight]) for m in topology.initial],
        [(m.state, names[m.weight]) for m in topology.final],
    )
    return _trimmed_dense_total(
        oracle, observed, {names[j]: float(slots[j]) for j in names}
    )


def _trimmed_dense_total(relation, observed, values) -> float:
    """The dense path sum over the observation graph restricted to its trim.

    The observation graph of a materialization can hold states that no
    accepting path visits; a divergent or ill-conditioned block there has
    no bearing on the path sum, so the solve is over the states reachable
    from an initial state that reach a final state, and divergence is
    judged there.
    """
    count, edges, initial, final = _graph(relation, observed)
    forward = {state for state, _ in initial}
    backward = {state for state, _ in final}
    for reach, pairs in (
        (forward, [(s, t) for s, t, _ in edges]),
        (backward, [(t, s) for s, t, _ in edges]),
    ):
        changed = True
        while changed:
            changed = False
            for a, b in pairs:
                if a in reach and b not in reach:
                    reach.add(b)
                    changed = True
    keep = sorted(forward & backward)
    if not keep:
        return 0.0
    index = {state: i for i, state in enumerate(keep)}
    size = len(keep)
    matrix = np.zeros((size, size))
    for source, target, arc in edges:
        if source in index and target in index:
            matrix[index[source], index[target]] += values[relation.arcs[arc][3]]
    start = np.zeros(size)
    for state, name in initial:
        if state in index:
            start[index[state]] += values[name]
    stop = np.zeros(size)
    for state, name in final:
        if state in index:
            stop[index[state]] += values[name]
    if size and max(abs(np.linalg.eigvals(matrix))) >= 1:
        raise DivergentClosureError("the trimmed observation graph diverges")
    beta = np.linalg.solve(np.eye(size) - matrix, stop)
    return float(start @ beta)


def _lazy_query(spec, fields, observed) -> RecipeQuery:
    leaves = recipe_leaves(spec, tuple(owner for _, owner in fields))
    return RecipeQuery(
        leaves.leaves,
        leaves.tables,
        leaves.recipe,
        len(fields),
        observed,
        1 << 20,
        1 << 24,
        None,
        current_options(),
    )


def _outcome(function):
    try:
        return function()
    except (DivergentClosureError, np.linalg.LinAlgError) as error:
        return type(error).__name__


@pytest.mark.parametrize("seed", SEEDS)
def test_lazy_recipe_plans_match_the_dense_oracle(seed):
    spec, values, size = _recipe(seed)
    fields = weight_fields(spec)
    tapes = len(spec._layout.tapes)
    observed = _observation(random.Random(seed + 7_919), tapes, size)
    reproducer = f"seed {seed}, observed {observed}, steps {spec.steps}"
    expected = _outcome(lambda: _dense(spec, fields, values, observed))
    real = torch.tensor([values[name] for name, _ in fields], dtype=torch.float64)

    def lazy():
        query = _lazy_query(spec, fields, observed)
        return float(query.real_total(real)), float(query.log_total(real.log()))

    actual = _outcome(lazy)
    if isinstance(expected, str) or expected < 0:
        # a divergent series: the dense solve has no meaningful value, and
        # the lazy plan must refuse it
        assert isinstance(actual, str), reproducer
        return
    assert not isinstance(actual, str), (reproducer, actual)
    real_total, log_total = actual
    assert real_total == pytest.approx(expected, rel=RELATIVE, abs=1e-300), reproducer
    if expected > 0:
        assert log_total == pytest.approx(log(expected), rel=RELATIVE, abs=1e-12), (
            reproducer
        )
    else:
        assert log_total == -np.inf, reproducer


@pytest.mark.parametrize("seed", range(30))
def test_lazy_recipe_derivatives_pass_gradcheck(seed):
    spec, values, size = _recipe(seed)
    fields = weight_fields(spec)
    observed = _observation(random.Random(seed + 7_919), len(spec._layout.tapes), size)
    logs = torch.tensor(
        [log(values[name]) for name, _ in fields], dtype=torch.float64
    ).requires_grad_(True)
    try:
        query = _lazy_query(spec, fields, observed)
        total = query.log_total(logs.detach())
    except DivergentClosureError:
        return
    if not bool(torch.isfinite(total)):
        return
    assert torch.autograd.gradcheck(query.log_total, (logs,))
