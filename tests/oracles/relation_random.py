"""A seeded generator of machines, words, and observation patterns.

A generated primitive machine has 1 to 6 states, 1 to 3 tapes, alphabets
of 2 to 5 symbols, arcs that are epsilon on any subset of tapes, and
cycles whose series converge: the weights leaving each state (its arcs
and its final weight) sum to a pinned radius below one, so the matrix of
any observation graph, with any tapes unobserved, has spectral radius at
most that radius. Some arcs share a weight name, so tied weights are
covered. A failing case prints its machine as QVR source and its words.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from tests.oracles.relation_paths import Relation, Word, primitive


@dataclass(frozen=True)
class Case:
    """One generated machine with its weights, observation, and reproducer.

    Parameters
    ----------
    relation : Relation
        The machine in the oracle's authored form.
    values : dict
        The real value of each weight name.
    observed : tuple
        A word or None per tape.
    seed : int
        The seed that generated the case.
    """

    relation: Relation
    values: dict[str, float]
    observed: tuple[Word | None, ...]
    seed: int

    def source(self) -> str:
        """The machine as QVR source, with the words, for a reproducer."""
        lines = [f"# seed {self.seed}, observed {self.observed}"]
        for tape, size in enumerate(self.relation.alphabets):
            lines.append(f"object T{tape} : FinSet {size}")
        states = 1 + max(
            [0]
            + [max(s, t) for s, t, _, _ in self.relation.arcs]
            + [s for s, _ in (*self.relation.initial, *self.relation.final)]
        )
        lines.append(f"relation r [algebra=markov, states={states}]")
        for tape in range(len(self.relation.alphabets)):
            role = "input" if tape < self.relation.inputs else "output"
            lines.append(f"    {role} T{tape}")
        for state, name in self.relation.initial:
            lines.append(f"    initial {state} [weight={name}]")
        for source, target, labels, name in self.relation.arcs:
            shown = ", ".join(
                "eps" if label is None else str(label) for label in labels
            )
            lines.append(
                f"    arc {source} -> {target} [labels=({shown}), weight={name}]"
            )
        for state, name in self.relation.final:
            lines.append(f"    final {state} [weight={name}]")
        lines.append("# values " + repr(self.values))
        return "\n".join(lines)


def machine(
    seed: int,
    *,
    max_states: int = 6,
    max_tapes: int = 3,
    radius: float = 0.8,
    consuming: bool = False,
) -> tuple[Relation, dict[str, float]]:
    """Generate one machine and its weights.

    Parameters
    ----------
    seed : int
        The seed.
    max_states, max_tapes : int
        The size bounds.
    radius : float
        The total weight leaving each state.
    consuming : bool
        Whether every arc must consume a symbol on some tape (the
        enumeration oracle needs it).

    Returns
    -------
    tuple
        The machine and the value of each weight name.
    """
    rng = random.Random(seed)
    states = rng.randint(1, max_states)
    tapes = rng.randint(1, max_tapes)
    alphabets = [rng.randint(2, 5) for _ in range(tapes)]
    inputs = rng.randint(0, tapes)
    arcs = []
    for _ in range(rng.randint(states, 3 * states + 2)):
        labels: list[int | None] = []
        for size in alphabets:
            labels.append(None if rng.random() < 0.35 else rng.randrange(size))
        if consuming and all(label is None for label in labels):
            tape = rng.randrange(tapes)
            labels[tape] = rng.randrange(alphabets[tape])
        arcs.append([rng.randrange(states), rng.randrange(states), tuple(labels)])
    finals = sorted(rng.sample(range(states), rng.randint(1, states)))
    initials = sorted(rng.sample(range(states), rng.randint(1, min(2, states))))
    shared = [f"s{k}" for k in range(rng.randint(1, 3))]
    raw: dict[str, float] = {}
    named_arcs = []
    out: dict[int, list[str]] = {state: [] for state in range(states)}
    for index, (source, target, labels) in enumerate(arcs):
        name = rng.choice(shared) if rng.random() < 0.3 else f"a{index}"
        named_arcs.append((source, target, labels, name))
        out[source].append(name)
        raw.setdefault(name, rng.uniform(0.2, 1.0))
    for state in finals:
        name = f"f{state}"
        out[state].append(name)
        raw[name] = rng.uniform(0.2, 1.0)
    for state in initials:
        raw[f"i{state}"] = rng.uniform(0.3, 1.0)
    # a shared name leaves several states, so scale every name by the
    # largest total leaving any state
    totals = [sum(raw[name] for name in names) for names in out.values() if names]
    scale = radius / max(totals) if totals else 1.0
    values = {
        name: (value if name.startswith("i") else value * scale)
        for name, value in raw.items()
    }
    relation = primitive(
        alphabets,
        inputs,
        named_arcs,
        [(state, f"i{state}") for state in initials],
        [(state, f"f{state}") for state in finals],
    )
    return relation, values


def words(
    seed: int, relation: Relation, max_length: int = 3, unobserved: float = 0.3
) -> tuple[Word | None, ...]:
    """Generate an observation: a word or None for each tape.

    Parameters
    ----------
    seed : int
        The seed.
    relation : Relation
        The machine.
    max_length : int
        The longest word.
    unobserved : float
        The probability that a tape is unobserved.

    Returns
    -------
    tuple
        The observation.
    """
    rng = random.Random(seed)
    walked = _walk(rng, relation) if rng.random() < 0.8 else None
    if walked is not None:
        return tuple(
            None
            if rng.random() < unobserved
            else word[: max_length + 2]
            if len(word) <= max_length + 2
            else None
            for word in walked
        )
    result: list[Word | None] = []
    for size in relation.alphabets:
        if rng.random() < unobserved:
            result.append(None)
        else:
            result.append(
                tuple(rng.randrange(size) for _ in range(rng.randint(0, max_length)))
            )
    return tuple(result)


def _walk(rng: random.Random, relation: Relation) -> tuple[Word, ...] | None:
    """The words of a random accepting walk, so most observations have mass."""
    outgoing: dict[int, list[tuple[int, tuple[int | None, ...]]]] = {}
    for source, target, labels, _ in relation.arcs:
        outgoing.setdefault(source, []).append((target, labels))
    finals = {state for state, _ in relation.final}
    state = rng.choice(relation.initial)[0]
    tapes: list[list[int]] = [[] for _ in relation.alphabets]
    for _ in range(12):
        choices = outgoing.get(state, [])
        if state in finals and (not choices or rng.random() < 0.3):
            return tuple(tuple(word) for word in tapes)
        if not choices:
            return None
        state, labels = rng.choice(choices)
        for tape, label in enumerate(labels):
            if label is not None:
                tapes[tape].append(label)
    return tuple(tuple(word) for word in tapes) if state in finals else None


def case(seed: int, **options: object) -> Case:
    """Generate one machine and one observation from a seed.

    Parameters
    ----------
    seed : int
        The seed.
    **options : object
        Passed to `machine`.

    Returns
    -------
    Case
        The case.
    """
    relation, values = machine(seed, **options)  # type: ignore[arg-type]
    return Case(relation, values, words(seed + 1_000_003, relation), seed)


__all__ = ["Case", "case", "machine", "words"]
