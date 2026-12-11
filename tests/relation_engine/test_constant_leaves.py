"""Constant leaves are optimized without changing a path sum or its derivatives.

A leaf whose every weight is a constant is trimmed, and when it is acyclic
and ArcWeight is installed, determinized and minimized before planning
(`optimize_constant_leaf`). The tests compare the optimized leaf with the
authored one, which the rest of the regime checks against the oracles:

- on random constant machines (one to three tapes, two to six states,
  epsilon on any subset of tapes, ambiguous label sequences, dead arcs of
  weight zero, acyclic and cyclic), the path sum of every observation
  pattern, in the real and the log semiring;
- on random recipes mixing live and constant primitives, the path sum and
  its derivative with respect to every live field, under each structural
  backend;
- through QVR, every member that reads the optimized recipe (`weight`,
  `log_prob`, `expected_counts`, single and batched) with the `constants`
  switch on and off, in both algebras, while `entropy`, a function of the
  path law, reads the authored recipe;
- structurally, that an ambiguous lexicon becomes its minimal
  deterministic machine, that a cyclic leaf is only trimmed, and that a
  leaf with no accepting path of nonzero weight becomes the empty machine.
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
from quivers.core.relations.engine import (
    ObservationQuery,
    RecipeQuery,
    current_options,
    engine_options,
    leaf_arrays,
    optimize_constant_leaf,
)
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers.dsl import parse
from quivers.dsl.compiler import Compiler
from quivers.qiec._text_relation_contract import slot_constants, weight_fields
from quivers.qiec._text_relation import _query_for, recipe_leaves
from quivers.qiec.contracts import ParameterId
from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.foreign import TextRelationQuery
from quivers.qiec.relation_cascades import RelationCascadeSpec, RelationCascadeStep
from quivers.qiec.relations import RationalRelationSpec
from tests.relation_engine.test_batch import _word

SEEDS = range(150)
"""Pinned seeds of the random constant machines."""

RECIPE_SEEDS = range(120)
"""Pinned seeds of the random recipes."""

RELATIVE = 1e-9
"""Agreement of the optimized leaf with the authored one."""

DETERMINIZE = (False, True) if arcweight_module() is not None else (False,)
"""Trimming always; determinizing and minimizing where ArcWeight is installed."""

BACKENDS = ("numpy", "arcweight") if arcweight_module() is not None else ("numpy",)
"""The structural backends that compile the recipe plans."""


def _topology(rng: random.Random, tapes: int, size: int, acyclic: bool):
    """A random machine with one weight name per mark, and its weights."""
    states = rng.randint(2, 6)
    alphabet = StringSet(alphabet=FinSet(name="A", cardinality=size))
    values: list[float] = []

    def slot(value: float) -> int:
        values.append(value)
        return len(values) - 1

    arcs = []
    for source in range(states):
        targets = range(source + 1, states) if acyclic else range(states)
        if not targets:
            continue
        count = rng.randint(1, 3)
        labels = []
        for _ in range(count):
            if labels and rng.random() < 0.4:
                # the same labels again: an ambiguous label sequence
                labels.append(rng.choice(labels))
            else:
                labels.append(
                    tuple(
                        None if rng.random() < 0.3 else rng.randrange(size)
                        for _ in range(tapes)
                    )
                )
        for label in labels:
            weight = 0.0 if rng.random() < 0.1 else 0.8 / count * rng.uniform(0.3, 1.0)
            arcs.append(
                Arc(
                    source=source,
                    target=rng.choice(targets),
                    labels=label,
                    weight=slot(weight),
                )
            )
    initial = [Boundary(state=0, weight=slot(1.0))]
    if rng.random() < 0.3:
        initial.append(
            Boundary(state=rng.randrange(1, states), weight=slot(rng.uniform(0.2, 1.0)))
        )
    finals = sorted(rng.sample(range(states), rng.randint(1, states)))
    final = tuple(
        Boundary(state=state, weight=slot(rng.uniform(0.2, 1.0))) for state in finals
    )
    topology = RelationTopology(
        tapes=(alphabet,) * tapes,
        input_tapes=1 if tapes > 1 else 0,
        n_states=states,
        arcs=tuple(arcs),
        initial=tuple(initial),
        final=final,
        weight_names=tuple(f"w{index}" for index in range(len(values))),
    )
    return topology, np.array(values)


def _observations(rng: random.Random, tapes: int, size: int, count: int):
    patterns = [tuple(None for _ in range(tapes))]
    for _ in range(count):
        patterns.append(
            tuple(
                None
                if rng.random() < 0.35
                else tuple(rng.randrange(size) for _ in range(rng.randint(0, 3)))
                for _ in range(tapes)
            )
        )
    return patterns


def _totals(leaf, tables, log_values, alphabets, observed):
    """The real and log path sums of one observation of a single leaf."""
    log_slots = torch.as_tensor(log_values, dtype=torch.float64)
    query = ObservationQuery(
        leaf, tables, alphabets, observed, None, None, None, current_options()
    )
    return float(query.real_total(log_slots.exp())), float(query.log_total(log_slots))


@pytest.mark.parametrize("determinize", DETERMINIZE)
@pytest.mark.parametrize("seed", SEEDS)
def test_an_optimized_leaf_keeps_every_path_sum(seed, determinize):
    rng = random.Random(seed)
    tapes, size = rng.randint(1, 3), rng.randint(2, 3)
    acyclic = seed % 2 == 0
    topology, values = _topology(rng, tapes, size, acyclic)
    leaf, tables = leaf_arrays(topology)
    with np.errstate(divide="ignore"):
        logs = np.log(values)
    optimized, new_tables, new_logs = optimize_constant_leaf(
        leaf, tables, logs, determinize
    )
    alphabets = (size,) * tapes
    for observed in _observations(random.Random(seed + 7_919), tapes, size, 5):
        reproducer = f"seed {seed}, observed {observed}, topology {topology}"
        real, logged = _totals(leaf, tables, logs, alphabets, observed)
        new_real, new_logged = _totals(
            optimized, new_tables, new_logs, alphabets, observed
        )
        assert new_real == pytest.approx(real, rel=RELATIVE, abs=1e-300), reproducer
        if real > 0:
            assert new_logged == pytest.approx(logged, rel=RELATIVE), reproducer
        else:
            assert new_logged == logged == -np.inf, reproducer


def _ambiguous_lexicon():
    """Words over {0, 1, 2} as one path each, two entries for "01", and a dead state.

    The relation is ``01 -> 0.25 + 0.125``, ``02 -> 0.25``, ``11 -> 0.5``,
    ``12 -> 0.5``. After ``0`` the second letter is ``1`` or ``2`` in the
    ratio 0.6 to 0.4, after ``1`` in the ratio 0.5 to 0.5, so the minimal
    deterministic acceptor keeps both states: the start, the state after
    each first letter, and one final state.
    """
    alphabet = StringSet(alphabet=FinSet(name="A", cardinality=3))
    words = [
        ((0, 1), 0.25),
        ((0, 1), 0.125),
        ((0, 2), 0.25),
        ((1, 1), 0.5),
        ((1, 2), 0.5),
    ]
    arcs, values = [], []
    state = 0
    for word, weight in words:
        previous = 0
        for position, symbol in enumerate(word):
            state += 1
            value = weight if position == 0 else 1.0
            arcs.append(
                Arc(source=previous, target=state, labels=(symbol,), weight=len(values))
            )
            values.append(value)
            previous = state
    final = tuple(Boundary(state=s, weight=len(values)) for s in range(2, state + 1, 2))
    values.append(1.0)
    # a dead state: reachable, never final
    arcs.append(Arc(source=0, target=state + 1, labels=(2,), weight=len(values)))
    values.append(0.5)
    initial = (Boundary(state=0, weight=len(values)),)
    values.append(1.0)
    topology = RelationTopology(
        tapes=(alphabet,),
        input_tapes=0,
        n_states=state + 2,
        arcs=tuple(arcs),
        initial=initial,
        final=final,
        weight_names=tuple(f"w{index}" for index in range(len(values))),
    )
    return topology, np.log(np.array(values))


@pytest.mark.skipif(
    arcweight_module() is None, reason="the optional arcweight package is not installed"
)
def test_an_ambiguous_lexicon_becomes_its_minimal_deterministic_machine():
    topology, logs = _ambiguous_lexicon()
    leaf, tables = leaf_arrays(topology)
    trimmed, _, _ = optimize_constant_leaf(leaf, tables, logs, False)
    minimal, new_tables, new_logs = optimize_constant_leaf(leaf, tables, logs, True)
    # the authored leaf: its pre-start state, eleven states, the dead one
    assert leaf.num_states == 13
    # trimming removes the dead state and its arc
    assert (trimmed.num_states, trimmed.num_arcs) == (12, 11)
    # the pre-start arc is a symbol of its own, so the minimal machine reads
    # it, then the first letter (two arcs), then the second (two per state)
    assert (minimal.num_states, minimal.num_arcs) == (5, 7)
    for word, weight in {
        (0, 1): 0.375,
        (0, 2): 0.25,
        (1, 1): 0.5,
        (1, 2): 0.5,
        (2,): 0.0,
        (0,): 0.0,
    }.items():
        real, _ = _totals(minimal, new_tables, new_logs, (3,), (word,))
        assert real == pytest.approx(weight, rel=1e-12, abs=1e-300), word


@pytest.mark.parametrize("determinize", DETERMINIZE)
def test_a_cyclic_leaf_is_only_trimmed(determinize):
    alphabet = StringSet(alphabet=FinSet(name="A", cardinality=2))
    topology = RelationTopology(
        tapes=(alphabet,),
        input_tapes=0,
        n_states=3,
        arcs=(
            Arc(source=0, target=0, labels=(0,), weight=0),
            Arc(source=0, target=0, labels=(0,), weight=1),
            Arc(source=0, target=1, labels=(1,), weight=0),
            Arc(source=0, target=2, labels=(1,), weight=1),
        ),
        initial=(Boundary(state=0, weight=2),),
        final=(Boundary(state=1, weight=2),),
        weight_names=("a", "b", "one"),
    )
    leaf, tables = leaf_arrays(topology)
    logs = np.log([0.25, 0.5, 1.0])
    optimized, new_tables, new_logs = optimize_constant_leaf(
        leaf, tables, logs, determinize
    )
    # state 2 is dead; the two parallel loops stay two arcs
    assert (optimized.num_states, optimized.num_arcs) == (3, 4)
    # sum over n of 0.75^n * 0.25 * 1 = 1
    real, _ = _totals(optimized, new_tables, new_logs, (2,), (None,))
    assert real == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("determinize", DETERMINIZE)
def test_a_leaf_without_an_accepting_path_becomes_empty(determinize):
    alphabet = StringSet(alphabet=FinSet(name="A", cardinality=2))
    topology = RelationTopology(
        tapes=(alphabet, alphabet),
        input_tapes=1,
        n_states=2,
        arcs=(Arc(source=0, target=1, labels=(0, None), weight=0),),
        initial=(Boundary(state=0, weight=1),),
        final=(Boundary(state=1, weight=1),),
        weight_names=("zero", "one"),
    )
    leaf, tables = leaf_arrays(topology)
    with np.errstate(divide="ignore"):
        logs = np.log([0.0, 1.0])
    optimized, new_tables, new_logs = optimize_constant_leaf(
        leaf, tables, logs, determinize
    )
    assert (optimized.num_states, optimized.num_arcs, len(new_logs)) == (1, 0, 0)
    assert not optimized.final_weights.any()
    real, logged = _totals(optimized, new_tables, new_logs, (2, 2), (None, None))
    assert (real, logged) == (0.0, -np.inf)


def test_a_slot_without_a_value_is_refused():
    topology, logs = _ambiguous_lexicon()
    leaf, tables = leaf_arrays(topology)
    with pytest.raises(ValueError, match="needs a value"):
        optimize_constant_leaf(leaf, tables, logs[:-1], False)


def _primitive(rng: random.Random, tag: str, size: int, tapes: int, inputs: int):
    """A random primitive whose weights are live or, half the time, constants."""
    topology, values = _topology(rng, tapes, size, rng.random() < 0.5)
    topology = RelationTopology(
        tapes=topology.tapes,
        input_tapes=inputs,
        n_states=topology.n_states,
        arcs=topology.arcs,
        initial=topology.initial,
        final=topology.final,
        weight_names=tuple(f"{tag}_{name}" for name in topology.weight_names),
    )
    owners = tuple(
        ParameterId.derive("constant_test", "relation_weights", name)
        for name in topology.weight_names
    )
    constant = rng.random() < 0.6
    spec = RationalRelationSpec.of(
        topology,
        MARKOV,
        owners,
        tuple(float(value) for value in values) if constant else (),
    )
    return spec, dict(zip(topology.weight_names, values.tolist(), strict=True))


def _recipe(seed: int):
    """A random recipe of two or three primitives, some of them constant."""
    rng = random.Random(seed)
    size = rng.randint(2, 3)
    steps: list[RelationCascadeStep] = []
    values: dict[str, float] = {}

    def leaf(tapes: int, inputs: int) -> int:
        spec, found = _primitive(rng, f"p{len(steps)}", size, tapes, inputs)
        values.update(found)
        steps.append(RelationCascadeStep(name=f"p{len(steps)}", primitive=spec))
        return len(steps) - 1

    def step(operation: str, operands: tuple[int, ...], **extra) -> int:
        steps.append(
            RelationCascadeStep(
                name=f"s{len(steps)}", operation=operation, operands=operands, **extra
            )
        )
        return len(steps) - 1

    shape = rng.choice(("compose", "compose3", "closure", "intersect", "union"))
    if shape == "compose":
        step("compose", (leaf(2, 1), leaf(2, 1)))
    elif shape == "compose3":
        first = step("compose", (leaf(2, 1), leaf(2, 1)))
        step("compose", (first, leaf(2, 1)))
    elif shape == "closure":
        outer = leaf(2, 1)
        step("compose", (outer, step("closure", (leaf(2, 1),))))
    elif shape == "intersect":
        step("intersect", (leaf(1, 0), step("closure", (leaf(1, 0),))))
    else:
        step("union", (leaf(2, 1), leaf(2, 1)))
    return RelationCascadeSpec(steps=tuple(steps)), values, size


def _outcome(function):
    try:
        return function()
    except (DivergentClosureError, np.linalg.LinAlgError) as error:
        return type(error).__name__


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("seed", RECIPE_SEEDS)
def test_constant_leaves_keep_recipe_path_sums_and_field_derivatives(seed, backend):
    spec, values, size = _recipe(seed)
    every = weight_fields(spec, constants=True)
    owners = tuple(owner for _, owner in every)
    constants = slot_constants(spec)
    live = [index for index, (label, _) in enumerate(every) if label not in constants]
    base = torch.tensor(
        [constants.get(label, values.get(label)) for label, _ in every],
        dtype=torch.float64,
    )
    tapes = len(spec._layout.tapes)
    authored = recipe_leaves(spec, owners)
    rng = random.Random(seed + 104_729)
    with engine_options(backend=backend):
        for determinize in DETERMINIZE:
            optimized = recipe_leaves(spec, owners, True, determinize)
            # a constant primitive reads only the slots after the fields (an
            # empty one reads none), a live one only fields
            primitives = [step.primitive for step in spec.steps if step.primitive]
            for primitive, (_, mapping) in zip(
                primitives, optimized.tables, strict=True
            ):
                appended = mapping >= len(every)
                if None not in primitive.slot_constants:
                    assert bool(appended.all()), f"seed {seed}: not optimized"
                else:
                    assert not bool(appended.any()), f"seed {seed}: optimized"
            extra = torch.tensor(optimized.constants, dtype=torch.float64)
            for observed in _observations(rng, tapes, size, 3):
                reproducer = f"seed {seed}, {determinize}, observed {observed}"

                def evaluate(leaves, slots):
                    query = RecipeQuery(
                        leaves.leaves,
                        leaves.tables,
                        leaves.recipe,
                        len(slots),
                        observed,
                        1 << 20,
                        1 << 24,
                        None,
                        current_options(),
                    )
                    theta = slots.log().detach().requires_grad_(True)
                    total = query.log_total(theta)
                    real = float(query.real_total(slots).detach())
                    if not bool(torch.isfinite(total)):
                        return real, float(total.detach()), None
                    (gradient,) = torch.autograd.grad(total, theta, allow_unused=True)
                    gradient = torch.zeros_like(theta) if gradient is None else gradient
                    return (
                        real,
                        float(total.detach()),
                        gradient[: len(every)][live].tolist(),
                    )

                expected = _outcome(lambda: evaluate(authored, base))
                actual = _outcome(lambda: evaluate(optimized, torch.cat((base, extra))))
                if isinstance(expected, str):
                    assert actual == expected, reproducer
                    continue
                assert not isinstance(actual, str), (reproducer, actual)
                assert actual[0] == pytest.approx(
                    expected[0], rel=RELATIVE, abs=1e-300
                ), reproducer
                if expected[2] is None:
                    assert actual[2] is None, reproducer
                    continue
                assert actual[1] == pytest.approx(expected[1], rel=RELATIVE), reproducer
                assert actual[2] == pytest.approx(expected[2], rel=1e-7, abs=1e-12), (
                    reproducer
                )


_SOURCE = """
object Sigma : {a, b}

relation edit [algebra=ALGEBRA, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=ONE]
    arc 0 -> 0 [labels=(0, 0), weight=copy]
    arc 0 -> 0 [labels=(1, 1), weight=copy]
    arc 0 -> 0 [labels=(0, 1), weight=sub]
    arc 0 -> 0 [labels=(1, 0), weight=sub]
    arc 0 -> 0 [labels=(0, eps), weight=del]
    arc 0 -> 0 [labels=(eps, 1), weight=ins]
    final 0 [weight=stop]

relation lexicon [algebra=ALGEBRA, states=7]
    input Sigma
    output Sigma
    initial 0 [weight=ONE]
    arc 0 -> 1 [labels=(0, 0), weight=QUARTER]
    arc 1 -> 2 [labels=(1, 1), weight=ONE]
    arc 0 -> 3 [labels=(0, 0), weight=EIGHTH]
    arc 3 -> 2 [labels=(1, 1), weight=ONE]
    arc 0 -> 4 [labels=(1, 1), weight=QUARTER]
    arc 4 -> 5 [labels=(0, 0), weight=HALF]
    arc 0 -> 6 [labels=(1, 0), weight=EIGHTH]
    final 2 [weight=ONE]
    final 4 [weight=HALF]
    final 5 [weight=ONE]

relation words = closure(lexicon)
relation heard = compose(edit, words)
"""

_ITEMS = [("ab", "ab"), ("abb", "abb"), ("a", None), ("ba", "bab"), ("", None)]

_LIMITS = RuntimeRecord(
    labels=("closure", "states", "work"),
    values=(torch.tensor(64), torch.tensor(4096), torch.tensor(65536)),
)


_MEMBERS = ("weight", "log_prob", "expected_counts", "entropy")
"""The generated members whose answers are compared."""


def _handlers(algebra: str):
    constants = (
        {"ONE": "1.0", "HALF": "0.5", "QUARTER": "0.25", "EIGHTH": "0.125"}
        if algebra == "markov"
        else {
            "ONE": "0.0",
            "HALF": repr(log(0.5)),
            "QUARTER": repr(log(0.25)),
            "EIGHTH": repr(log(0.125)),
        }
    )
    source = _SOURCE.replace("ALGEBRA", algebra)
    for key, value in constants.items():
        source = source.replace(key, value)
    # a module declares only the generated members it is asked for
    module = Compiler(
        parse(source),
        module_name=f"constant_{algebra}",
        members=tuple(f"heard.{member}" for member in _MEMBERS),
    ).qiec_module
    assert module is not None
    found = {}
    for handler in module.handlers:
        if isinstance(handler.foreign, TextRelationQuery):
            relation, _, _ = handler.name.partition(".")
            found[relation, handler.foreign.operation] = handler
    return found


def _record(adapter: TextRelationQuery, algebra: str):
    values = {"copy": 0.5, "sub": 0.125, "del": 0.0625, "ins": 0.0625, "stop": 0.5}
    labels = tuple(sorted(adapter.fields))
    tensors = []
    for label in labels:
        value = torch.tensor(values[label], dtype=torch.float64)
        tensors.append(value.log() if algebra == "logprob" else value)
    return RuntimeRecord(labels=labels, values=tuple(tensors))


def _answers(algebra: str, member: str, constants: bool, backend: str):
    handler = _handlers(algebra)["heard", member]
    adapter = handler.foreign
    assert isinstance(adapter, TextRelationQuery)
    query = _query_for(adapter, "heard")
    observations = tuple(
        tuple(_word(adapter, tape, text) for tape, text in enumerate(item))
        for item in _ITEMS
    )
    with engine_options(constants=constants, backend=backend):
        recipe = query.recipe_in(current_options())
        record = _record(adapter, algebra)
        singles = [
            query.evaluate((*observation, record, _LIMITS), handler.output_type)
            for observation in observations
        ]
        batch = query.evaluate_batch(
            (observations, record, _LIMITS), handler.output_type
        )
    return recipe, singles, batch, sorted(adapter.fields)


def _flat(value, fields) -> list[float]:
    if isinstance(value, RuntimeRecord):
        return [
            float(x)
            for label in fields
            for x in torch.as_tensor(value.field(label)).reshape(-1)
        ]
    return [float(x) for x in torch.as_tensor(value).reshape(-1)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("member", _MEMBERS)
@pytest.mark.parametrize("algebra", ["markov", "logprob"])
def test_qvr_members_agree_with_the_constants_switch_off(algebra, member, backend):
    on, singles_on, batch_on, fields = _answers(algebra, member, True, backend)
    off, singles_off, batch_off, _ = _answers(algebra, member, False, backend)
    assert off is not None and not off.constants
    if member == "entropy":
        # the path law depends on the authored paths of the lexicon
        assert on is off
    else:
        # the lexicon's slots follow the fields
        assert on is not None and on.constants
        lexicon_on = on.leaves[-1]
        lexicon_off = off.leaves[-1]
        assert lexicon_on.num_states < lexicon_off.num_states
    for left, right in zip(singles_on, singles_off, strict=True):
        assert _flat(left, fields) == pytest.approx(
            _flat(right, fields), rel=RELATIVE, abs=1e-12
        ), member
    assert _flat(batch_on, fields) == pytest.approx(
        _flat(batch_off, fields), rel=RELATIVE, abs=1e-12
    ), member
