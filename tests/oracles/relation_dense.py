"""Dense-matrix oracles for primitive relations, sharing no code with the engine.

The observation graph of a primitive relation is built as an explicit
dense matrix over every pair of a state and offsets into the observed
words, with each unobserved tape's labels ignored, so its words are
summed over. The path sum is ``i (I - M)^-1 f``: in float64 by
`numpy.linalg.solve`, and exactly in `fractions.Fraction` by Gaussian
elimination, which gives the closed form of every geometric series a
cycle contributes. Expected traversals are ``alpha[s] w beta[t] / Z``
summed over the arc's copies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import product

import numpy as np

from tests.oracles.relation_paths import Relation, Word


def _cells(observed: Sequence[Word | None]) -> list[tuple[int, ...]]:
    ranges = [range(len(word) + 1) for word in observed if word is not None]
    return list(product(*ranges))


def _graph(relation: Relation, observed: Sequence[Word | None]):
    """Arcs of the observation graph: (source index, target index, arc id)."""
    assert relation.operation == "primitive"
    states = 1 + max(
        [0]
        + [max(source, target) for source, target, _, _ in relation.arcs]
        + [state for state, _ in (*relation.initial, *relation.final)]
    )
    tapes = [tape for tape, word in enumerate(observed) if word is not None]
    words = [observed[tape] for tape in tapes]
    cells = _cells(observed)
    position = {cell: index for index, cell in enumerate(cells)}
    count = states * len(cells)
    edges = []
    for arc, (source, target, labels, _) in enumerate(relation.arcs):
        for cell in cells:
            moved = list(cell)
            for column, tape in enumerate(tapes):
                label = labels[tape]
                if label is None:
                    continue
                word = words[column]
                assert word is not None
                if cell[column] == len(word) or word[cell[column]] != label:
                    break
                moved[column] += 1
            else:
                edges.append(
                    (
                        source * len(cells) + position[cell],
                        target * len(cells) + position[tuple(moved)],
                        arc,
                    )
                )
    start = position[(0,) * len(tapes)]
    end = position[tuple(len(word) for word in words if word is not None)]
    initial = [(state * len(cells) + start, name) for state, name in relation.initial]
    final = [(state * len(cells) + end, name) for state, name in relation.final]
    return count, edges, initial, final


def dense_summary(
    relation: Relation, observed: Sequence[Word | None], values: Mapping[str, float]
) -> tuple[float, np.ndarray]:
    """Path sum and expected traversals of each arc, in float64.

    Parameters
    ----------
    relation : Relation
        A primitive relation.
    observed : sequence
        A word or None per tape.
    values : mapping
        The real value of each weight name.

    Returns
    -------
    tuple
        The path sum and one expected traversal count per arc.
    """
    count, edges, initial, final = _graph(relation, observed)
    matrix = np.zeros((count, count))
    for source, target, arc in edges:
        matrix[source, target] += values[relation.arcs[arc][3]]
    start = np.zeros(count)
    for state, name in initial:
        start[state] += values[name]
    stop = np.zeros(count)
    for state, name in final:
        stop[state] += values[name]
    system = np.eye(count) - matrix
    alpha = np.linalg.solve(system.T, start)
    beta = np.linalg.solve(system, stop)
    total = float(start @ beta)
    counts = np.zeros(len(relation.arcs))
    if total > 0:
        for source, target, arc in edges:
            counts[arc] += (
                alpha[source] * values[relation.arcs[arc][3]] * beta[target] / total
            )
    return total, counts


def exact_total(
    relation: Relation,
    observed: Sequence[Word | None],
    values: Mapping[str, Fraction],
) -> Fraction:
    """The exact path sum by Gaussian elimination in rational arithmetic.

    Parameters
    ----------
    relation : Relation
        A primitive relation whose series converge.
    observed : sequence
        A word or None per tape.
    values : mapping
        The exact value of each weight name.

    Returns
    -------
    Fraction
        ``i (I - M)^-1 f`` exactly.
    """
    count, edges, initial, final = _graph(relation, observed)
    system = [[Fraction(int(i == j)) for j in range(count)] for i in range(count)]
    for source, target, arc in edges:
        system[source][target] -= values[relation.arcs[arc][3]]
    stop = [Fraction(0)] * count
    for state, name in final:
        stop[state] += values[name]
    # solve system @ beta = stop by elimination with exact pivots
    rows = [row[:] + [value] for row, value in zip(system, stop, strict=True)]
    for column in range(count):
        pivot = next(r for r in range(column, count) if rows[r][column] != 0)
        rows[column], rows[pivot] = rows[pivot], rows[column]
        lead = rows[column][column]
        rows[column] = [entry / lead for entry in rows[column]]
        for r in range(count):
            if r != column and rows[r][column] != 0:
                factor = rows[r][column]
                rows[r] = [
                    a - factor * b for a, b in zip(rows[r], rows[column], strict=True)
                ]
    beta = [row[-1] for row in rows]
    return sum((values[name] * beta[state] for state, name in initial), Fraction(0))


__all__ = ["dense_summary", "exact_total"]
