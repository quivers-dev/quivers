"""Best, ranked, and sampled accepting paths of a compiled plan.

A path of a plan is a sequence of plan arcs from the start state followed
by a final weight. Each slot its arcs and its final weight read is a
product of units (the weights a caller declares, each a field of its
weights record) raised to integer exponents; the path's uses are the sums
of those exponents, its weight is the product of each unit raised to its
uses, and its words are the labels its arcs write on the tapes that are
not observed.

Paths are ranked by a total order on these properties, so the result does
not depend on how the plan was compiled (backend, composition filter,
lazy or materialized composition) whenever paths differ in what a caller
can see. A path ranks before another when, in turn,

1. its weight is larger, compared exactly: every unit's weight is read
   as the rational number its float denotes, and a path's weight is the
   exact product (real semiring) of those numbers raised to their uses,
   or the exact sum of uses times log weights (log semiring);
2. it has fewer uses in all;
3. its words come first, tape by tape in tape order, a shorter word
   before a longer one and words of one length in symbol order;
4. its uses come first unit by unit, fewer uses of a lower unit first;
5. its plan arcs come first, fewer arcs first and then in arc order.

Only the last criterion reads the plan, and it separates only paths that
agree in weight, uses, and words. Each criterion is preserved when a
common prefix or suffix is added to both paths, so the best suffix from
every state is a dynamic program over the plan's components in reverse
topological order, by Bellman-Ford relaxation inside a cyclic component,
and the k best paths come from a best-first search whose priority is a
prefix completed by its best suffix, the n-shortest-paths algorithm of
Mohri and Riley (2002) with the best suffix as the shortest distance to
the final states. As there, a state is expanded at most k times: a later
prefix at the state ranks after k earlier ones under every common
suffix. For the k best distinct words, the words are ranked by their
best path, as in the n-best-strings problem of Mohri and Riley (2002);
where they determinize the automaton, this search drops a prefix that
reaches its state with the same words as an earlier one, since every
completion of it ranks after the same completion of the earlier one.

Sampling is forward filtering with backward sampling: the forward weights
of the plan's states come from one pass of the evaluator, a final state
is drawn in proportion to its forward weight times its final weight, and
each arc into the current state in proportion to its source's forward
weight times its own, back to the start.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from fractions import Fraction
from math import isfinite, isnan

import numpy as np
import torch

from quivers._values import ValueModel
from quivers.core.relations.engine.evaluate import LOG, PlanEvaluator, Semiring
from quivers.core.relations.queries import RelationLimitError

type Units = tuple[tuple[int, int], ...]
"""The units a slot counts, as ``(unit, exponent)`` pairs."""

type _Counts = dict[int, int]
type _Words = tuple[tuple[int, ...], ...]
type _Suffix = tuple[Fraction, int, _Words, _Counts, tuple[int, ...], int]
type _Key = tuple[
    Fraction,
    int,
    tuple[tuple[int, tuple[int, ...]], ...],
    tuple[tuple[int, int], ...],
    int,
    tuple[int, ...],
]


class PlanPath(ValueModel):
    """An accepting path of a compiled plan.

    Parameters
    ----------
    arcs : tuple of int
        The plan arcs in order from the start state.
    final : int
        The plan state whose final weight ends the path.
    """

    arcs: tuple[int, ...]
    final: int


def _exact(value: float) -> Fraction | None:
    """The rational number a finite float denotes.

    Parameters
    ----------
    value : float
        The weight in its semiring's encoding.

    Returns
    -------
    Fraction or None
        The exact value, or None for the zero of the log semiring.

    Raises
    ------
    ValueError
        If the weight is not a number or is infinite above.
    """
    if isnan(value) or value == float("inf"):
        raise ValueError("a path weight is outside the evaluation precision")
    if value == float("-inf"):
        return None
    return Fraction(value)


def _counts_key(counts: _Counts) -> tuple[tuple[int, int], ...]:
    """A tuple ordered as the dense use vectors are, lexicographically.

    At the first unit where two vectors differ, the one with fewer uses
    ranks first. Over the nonzero entries sorted by unit, the vector that
    reaches a unit the other does not use has more uses there, so units
    are negated; a vector that ends first has fewer uses after it.

    Parameters
    ----------
    counts : dict
        The nonzero uses of each unit.

    Returns
    -------
    tuple
        ``(-unit, uses)`` per nonzero unit, in unit order.
    """
    return tuple((-unit, counts[unit]) for unit in sorted(counts))


def _key(
    weight: Fraction,
    uses: int,
    words: _Words,
    counts: _Counts,
    arcs: tuple[int, ...],
) -> _Key:
    """The sort key of a path; a smaller key ranks first.

    Parameters
    ----------
    weight : Fraction
        The exact weight, as an element of the ordered semiring
        (a log weight or a positive real).
    uses : int
        The total uses.
    words : tuple
        The word on each free tape.
    counts : dict
        The uses of each unit.
    arcs : tuple of int
        The plan arcs.

    Returns
    -------
    tuple
        The key.
    """
    return (
        -weight,
        uses,
        tuple((len(word), word) for word in words),
        _counts_key(counts),
        len(arcs),
        arcs,
    )


def _merge(left: _Counts, right: _Counts) -> _Counts:
    """The uses of two parts of a path together.

    Parameters
    ----------
    left, right : dict
        The uses of each part.

    Returns
    -------
    dict
        Their sum.
    """
    if not right:
        return left
    if not left:
        return right
    total = dict(left)
    for unit, count in right.items():
        total[unit] = total.get(unit, 0) + count
    return total


class PathRanking:
    """The accepting paths of a plan at fixed weights, ranked.

    Parameters
    ----------
    evaluator : PlanEvaluator
        The plan bound to its slots.
    values : Sequence of float
        The weight of every unit in the semiring's encoding: log weights
        for the log semiring, values for the real one.
    semiring : Semiring
        The semiring the weights are read in.
    tapes : tuple of int
        The tapes whose words distinguish paths: those not observed.
    units : Sequence of Units or None
        The units each slot is the product of, with their exponents; None
        makes each slot its own unit, so `values` are the slot weights.

    Raises
    ------
    ValueError
        If a cycle of the plan has weight above one, so that no path has
        maximum weight, or a weight is not a number.
    """

    def __init__(
        self,
        evaluator: PlanEvaluator,
        values: Sequence[float],
        semiring: Semiring,
        tapes: tuple[int, ...],
        units: Sequence[Units] | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.log = semiring.name == "log"
        plan = evaluator.plan
        machine = plan.machine
        self.start = int(machine.start)
        exact = [self._value(float(value)) for value in values]
        counted: Sequence[Units] = (
            [((index, 1),) for index in range(len(exact))] if units is None else units
        )
        labels = machine.arc_labels[list(tapes)] if tapes else None
        arc_slots = _slot_rows(evaluator.arc_slots, evaluator.arc_slot)
        targets = machine.arc_targets.tolist()
        self.arcs: list[tuple[Fraction, int, _Words, _Counts, int] | None] = []
        for arc, row in enumerate(arc_slots):
            weight, uses, counts = self._product(row, exact, counted)
            if weight is None:
                self.arcs.append(None)
                continue
            words: _Words = ()
            if labels is not None:
                words = tuple(
                    (int(label) - 1,) if label > 0 else () for label in labels[:, arc]
                )
            self.arcs.append((weight, uses, words, counts, targets[arc]))
        self.finals: dict[int, tuple[Fraction, int, _Counts]] = {}
        final_rows = _slot_rows(evaluator.final_slots, evaluator.final_slot)
        for state, row in zip(evaluator.final_state.tolist(), final_rows, strict=True):
            weight, uses, counts = self._product(row, exact, counted)
            if weight is not None:
                self.finals[state] = (weight, uses, counts)
        self.empty: _Words = tuple(() for _ in tapes)
        sources = machine.arc_sources
        order = np.argsort(sources, kind="stable")
        bounds = np.searchsorted(sources[order], np.arange(machine.num_states + 1))
        self.outgoing = [
            order[bounds[state] : bounds[state + 1]].tolist()
            for state in range(machine.num_states)
        ]
        self.suffix = self._suffixes(plan.components, plan.component_cyclic)

    def _value(self, value: float) -> Fraction | None:
        """One unit's weight, exactly, or None for a zero weight."""
        if self.log:
            return _exact(value)
        if value < 0 or not isfinite(value):
            raise ValueError("a path weight is outside the evaluation precision")
        return Fraction(value) if value > 0 else None

    def _times(self, left: Fraction, right: Fraction) -> Fraction:
        """The product of two weights in the semiring."""
        return left + right if self.log else left * right

    def _product(
        self,
        row: list[int],
        exact: list[Fraction | None],
        counted: Sequence[Units],
    ) -> tuple[Fraction | None, int, _Counts]:
        """The weight and uses of the slots one arc or final weight reads.

        Parameters
        ----------
        row : list of int
            The slots, a slot past the end weighing one and counting none.
        exact : list
            The exact weight of each unit, None for zero.
        counted : Sequence
            The units each slot is the product of, with their exponents.

        Returns
        -------
        tuple
            The weight (None for zero), the total uses, and the uses per unit.
        """
        weight = Fraction(0) if self.log else Fraction(1)
        counts: _Counts = {}
        uses = 0
        for slot in row:
            if slot >= len(counted):
                continue
            for unit, exponent in counted[slot]:
                value = exact[unit]
                if value is None:
                    return None, 0, {}
                weight = self._times(
                    weight, value * exponent if self.log else value**exponent
                )
                counts[unit] = counts.get(unit, 0) + exponent
                uses += exponent
        return weight, uses, {unit: n for unit, n in counts.items() if n}

    def _through(self, arc: int, rest: _Suffix) -> _Suffix | None:
        """An arc followed by a suffix from its target.

        Parameters
        ----------
        arc : int
            The plan arc.
        rest : tuple
            The suffix from the arc's target.

        Returns
        -------
        tuple or None
            The longer suffix, or None for an arc of weight zero.
        """
        data = self.arcs[arc]
        if data is None:
            return None
        weight, uses, words, counts, _ = data
        r_weight, r_uses, r_words, r_counts, r_arcs, final = rest
        return (
            self._times(weight, r_weight),
            uses + r_uses,
            tuple(a + b for a, b in zip(words, r_words, strict=True))
            if words
            else r_words,
            _merge(counts, r_counts),
            (arc, *r_arcs),
            final,
        )

    def _stop(self, state: int) -> _Suffix | None:
        """The suffix that ends at a state with its final weight."""
        found = self.finals.get(state)
        if found is None:
            return None
        weight, uses, counts = found
        return (weight, uses, self.empty, counts, (), state)

    @staticmethod
    def _rank(suffix: _Suffix) -> _Key:
        """The key of a suffix, which orders suffixes from one state."""
        weight, uses, words, counts, arcs, _ = suffix
        return _key(weight, uses, words, counts, arcs)

    def _suffixes(
        self, components: np.ndarray, cyclic: np.ndarray
    ) -> list[_Suffix | None]:
        """The best suffix from every state, by components from the sinks.

        Parameters
        ----------
        components : numpy.ndarray
            The component of each state, numbered in topological order.
        cyclic : numpy.ndarray
            Whether each component has an internal arc.

        Returns
        -------
        list
            The best suffix from each state, None where no accepting path
            of positive weight leaves it.

        Raises
        ------
        ValueError
            If a cycle has weight above one.
        """
        best: list[_Suffix | None] = [None] * len(components)
        keys: list[_Key | None] = [None] * len(components)
        order = np.argsort(components, kind="stable")
        bounds = np.searchsorted(components[order], np.arange(len(cyclic) + 1))

        def relax(state: int, candidate: _Suffix | None) -> bool:
            if candidate is None:
                return False
            key = self._rank(candidate)
            current = keys[state]
            if current is not None and current <= key:
                return False
            best[state], keys[state] = candidate, key
            return True

        targets = [None if data is None else data[4] for data in self.arcs]
        for component in reversed(range(len(cyclic))):
            members = order[bounds[component] : bounds[component + 1]].tolist()
            for state in members:
                relax(state, self._stop(state))
                for arc in self.outgoing[state]:
                    target = targets[arc]
                    if target is None or components[target] == component:
                        continue
                    rest = best[target]
                    if rest is not None:
                        relax(state, self._through(arc, rest))
            if not cyclic[component]:
                continue
            for _ in range(len(members) + 1):
                changed = False
                for state in members:
                    for arc in self.outgoing[state]:
                        target = targets[arc]
                        if target is None or components[target] != component:
                            continue
                        rest = best[target]
                        if rest is not None and relax(state, self._through(arc, rest)):
                            changed = True
                if not changed:
                    break
            else:
                raise ValueError(
                    "a cycle of the observation has weight above one, so no "
                    "path has maximum weight"
                )
        return best

    def best(self) -> PlanPath:
        """The first path in the ranking.

        Returns
        -------
        PlanPath
            The best path.

        Raises
        ------
        ValueError
            If no accepting path has positive weight.
        """
        found = self.suffix[self.start]
        if found is None:
            raise ValueError("no accepting path of the observation has positive weight")
        return PlanPath(arcs=found[4], final=found[5])

    def ranked(
        self, k: int, distinct: bool = False, max_work: int | None = None
    ) -> tuple[PlanPath, ...]:
        """The first `k` paths of the ranking, or of distinct words.

        Parameters
        ----------
        k : int
            The number of paths; fewer are returned when fewer exist.
        distinct : bool
            Whether to return the best path of each of the `k` best distinct
            words (words on the free tapes), ranked by that path.
        max_work : int or None
            The most prefixes taken from the search queue.

        Returns
        -------
        tuple of PlanPath
            The paths in ranking order.

        Raises
        ------
        ValueError
            If `k` is negative.
        RelationLimitError
            If the search takes more than `max_work` prefixes.
        """
        if k < 0:
            raise ValueError("the number of ranked paths must be nonnegative")
        result: list[PlanPath] = []
        if k == 0 or self.suffix[self.start] is None:
            return ()
        one = Fraction(0) if self.log else Fraction(1)
        # a queue entry: its key, a tie counter, whether it is a complete
        # path, and the prefix (weight, uses, words, counts, arcs, state)
        queue: list[
            tuple[
                _Key,
                int,
                bool,
                tuple[Fraction, int, _Words, _Counts, tuple[int, ...], int],
            ]
        ] = []
        counter = 0

        def push(
            prefix: tuple[Fraction, int, _Words, _Counts, tuple[int, ...], int],
            complete: bool,
        ) -> None:
            nonlocal counter
            weight, uses, words, counts, arcs, state = prefix
            if complete:
                key = _key(weight, uses, words, counts, arcs)
            else:
                rest = self.suffix[state]
                if rest is None:
                    return
                r_weight, r_uses, r_words, r_counts, r_arcs, _ = rest
                key = _key(
                    self._times(weight, r_weight),
                    uses + r_uses,
                    tuple(a + b for a, b in zip(words, r_words, strict=True)),
                    _merge(counts, r_counts),
                    arcs + r_arcs,
                )
            heapq.heappush(queue, (key, counter, complete, prefix))
            counter += 1

        push((one, 0, self.empty, {}, (), self.start), False)
        expanded: dict[int, int] = {}
        reached: set[tuple[int, _Words]] = set()
        seen: set[_Words] = set()
        work = 0
        while queue and len(result) < k:
            _, _, complete, prefix = heapq.heappop(queue)
            work += 1
            if max_work is not None and work > max_work:
                raise RelationLimitError("path ranking exceeds max_work")
            weight, uses, words, counts, arcs, state = prefix
            if complete:
                if distinct:
                    if words in seen:
                        continue
                    seen.add(words)
                result.append(PlanPath(arcs=arcs, final=state))
                continue
            if distinct:
                if (state, words) in reached:
                    continue
                reached.add((state, words))
            else:
                expanded[state] = expanded.get(state, 0) + 1
                if expanded[state] > k:
                    continue
            stop = self.finals.get(state)
            if stop is not None:
                f_weight, f_uses, f_counts = stop
                push(
                    (
                        self._times(weight, f_weight),
                        uses + f_uses,
                        words,
                        _merge(counts, f_counts),
                        arcs,
                        state,
                    ),
                    True,
                )
            for arc in self.outgoing[state]:
                data = self.arcs[arc]
                if data is None:
                    continue
                a_weight, a_uses, a_words, a_counts, target = data
                push(
                    (
                        self._times(weight, a_weight),
                        uses + a_uses,
                        tuple(a + b for a, b in zip(words, a_words, strict=True))
                        if a_words
                        else words,
                        _merge(counts, a_counts),
                        (*arcs, arc),
                        target,
                    ),
                    False,
                )
        return tuple(result)


def _slot_rows(matrix: torch.Tensor | None, single: torch.Tensor) -> list[list[int]]:
    """The slots each row reads, from the evaluator's slot layout.

    Parameters
    ----------
    matrix : torch.Tensor or None
        For a recipe plan, the padded slots of every row.
    single : torch.Tensor
        For a single machine, the one slot of every row.

    Returns
    -------
    list of list of int
        The slots of each row; a padded entry is past the last slot.
    """
    if matrix is None:
        return [[slot] for slot in single.tolist()]
    return matrix.tolist()


def path_slots(evaluator: PlanEvaluator, path: PlanPath) -> list[int]:
    """The slots a path reads, once per use, padding left out.

    Parameters
    ----------
    evaluator : PlanEvaluator
        The plan bound to its slots.
    path : PlanPath
        The path.

    Returns
    -------
    list of int
        The slots of its arcs in order, then those of its final weight.
    """
    rows = _slot_rows(evaluator.arc_slots, evaluator.arc_slot)
    final_rows = _slot_rows(evaluator.final_slots, evaluator.final_slot)
    finals = dict(zip(evaluator.final_state.tolist(), final_rows, strict=True))
    bound = evaluator.slot_count if evaluator.arc_slots is not None else None
    used = [slot for arc in path.arcs for slot in rows[arc]]
    used.extend(finals[path.final])
    return [slot for slot in used if bound is None or slot < bound]


def path_words(evaluator: PlanEvaluator, path: PlanPath) -> tuple[tuple[int, ...], ...]:
    """The word a path writes on every tape of the plan.

    Parameters
    ----------
    evaluator : PlanEvaluator
        The plan bound to its slots.
    path : PlanPath
        The path.

    Returns
    -------
    tuple of tuple of int
        The symbols of each tape in order, epsilon left out.
    """
    labels = evaluator.plan.machine.arc_labels[:, list(path.arcs)]
    return tuple(tuple(int(label) - 1 for label in row if label > 0) for row in labels)


class PathSampler:
    """Draws of accepting paths of a plan, in proportion to their weights.

    The forward weights are computed once; each draw picks a final state
    and then, back to the start, an arc into the current state, each in
    proportion to the forward weight of what precedes it times its own
    weight. At the start state the empty prefix, of weight one, competes
    with the arcs into it and ends the draw.

    Parameters
    ----------
    evaluator : PlanEvaluator
        The plan bound to its slots.
    log_slots : torch.Tensor
        The log weight of each slot.

    Raises
    ------
    ValueError
        If no accepting path has positive weight or the path weights do
        not have a finite sum.
    """

    def __init__(self, evaluator: PlanEvaluator, log_slots: torch.Tensor) -> None:
        with torch.no_grad():
            logs = log_slots.detach().to(torch.float64)
            self.alpha = evaluator.state_totals(logs, LOG)
            self.weights = evaluator.arc_weights(logs, None, LOG)
            finals = evaluator.final_weights(logs, LOG)
        self.final_states = evaluator.final_state
        ending = self.alpha.index_select(0, self.final_states) + finals
        if not bool(torch.isfinite(torch.logsumexp(ending, 0))):
            raise ValueError("path operation requires a positive finite normalizer")
        self.ending = ending.softmax(0)
        machine = evaluator.plan.machine
        targets = machine.arc_targets
        self.order = np.argsort(targets, kind="stable")
        self.bounds = np.searchsorted(
            targets[self.order], np.arange(machine.num_states + 1)
        )
        self.sources = evaluator.arc_source
        self.start = int(machine.start)
        self._choices: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _incoming(self, state: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The arcs into a state and the probability of each as its last arc.

        Parameters
        ----------
        state : int
            The plan state.

        Returns
        -------
        tuple of torch.Tensor
            The arcs, and their probabilities; at the start state the
            probabilities lead with that of the empty prefix.
        """
        found = self._choices.get(state)
        if found is None:
            arcs = torch.as_tensor(
                self.order[self.bounds[state] : self.bounds[state + 1]].copy()
            )
            logits = self.alpha.index_select(
                0, self.sources.index_select(0, arcs)
            ) + self.weights.index_select(0, arcs)
            if state == self.start:
                logits = torch.cat((logits.new_zeros(1), logits))
            found = (arcs, logits.softmax(0))
            self._choices[state] = found
        return found

    def draw(
        self, generator: torch.Generator | None, max_steps: int | None
    ) -> PlanPath:
        """Draw one path.

        Parameters
        ----------
        generator : torch.Generator or None
            The source of randomness, on the CPU.
        max_steps : int or None
            The most arcs a drawn path may have.

        Returns
        -------
        PlanPath
            The drawn path.

        Raises
        ------
        ValueError
            If the generator is not on the CPU.
        RelationLimitError
            If the drawn path has more than `max_steps` arcs.
        """
        if generator is not None and generator.device.type != "cpu":
            raise ValueError("path sampling requires a CPU generator")
        pick = int(torch.multinomial(self.ending, 1, generator=generator).item())
        final = int(self.final_states[pick])
        state = final
        arcs: list[int] = []
        while True:
            incoming, probabilities = self._incoming(state)
            pick = int(torch.multinomial(probabilities, 1, generator=generator).item())
            if state == self.start:
                if pick == 0:
                    return PlanPath(arcs=tuple(reversed(arcs)), final=final)
                pick -= 1
            if max_steps is not None and len(arcs) == max_steps:
                raise RelationLimitError("sampled path exceeds max_steps")
            arc = int(incoming[pick])
            arcs.append(arc)
            state = int(self.sources[arc])


__all__ = [
    "PathRanking",
    "PathSampler",
    "PlanPath",
    "Units",
    "path_slots",
    "path_words",
]
