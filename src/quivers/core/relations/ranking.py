"""Exact ranking of the accepting paths of a weighted graph.

A graph here has numbered states, a start state, arcs that each read some
weight slots and write a symbol or nothing on each free tape, and final
weights that read slots too. Each slot is a product of units (the weights
a caller declares) raised to integer exponents; a path's uses are the sums
of those exponents, its weight is the product of each unit raised to its
uses, and its words are what its arcs write on the free tapes.

Paths are ranked by a total order on these properties. A path ranks
before another when, in turn,

1. its weight is larger, compared exactly: every unit's weight is read
   as the rational number its float denotes, and a path's weight is the
   exact product (real weights) of those numbers raised to their uses,
   or the exact sum of uses times log weights (log weights);
2. it has fewer uses in all;
3. its words come first, tape by tape in tape order, a shorter word
   before a longer one and words of one length in symbol order;
4. its uses come first unit by unit, fewer uses of a lower unit first;
5. its arcs come first, fewer arcs first and then in arc order.

Only the last criterion reads the graph, and it separates only paths that
agree in weight, uses, and words, so two graphs of one relation rank the
paths that differ in what a caller can see alike. Each criterion is
preserved when a common prefix or suffix is added to both paths, so the
best suffix from every state is a dynamic program over the graph's
strongly connected components from the sinks, by Bellman-Ford relaxation
inside a cyclic component, and the k best paths come from a best-first
search whose priority is a prefix completed by its best suffix, the
n-shortest-paths algorithm of Mohri and Riley (2002) with the best
suffix as the shortest distance to the final states. As there, a state
is reached by at most k prefixes: a later prefix at the state ranks after
k earlier ones under every common suffix. Each state's ways on (its final
weight and its arcs) are sorted once by the best path through them, and a
prefix queues only its next way on when one is taken, so the search does
work in proportion to k rather than to the arcs leaving a state. For the k
best distinct words, the words are ranked by their best path, as in the
n-best-strings problem of Mohri and Riley (2002) over the tropical
semiring; where they determinize the automaton, this search drops a
prefix that reaches its state with the same words as an earlier one,
since every completion of it ranks after the same completion of the
earlier one.

In ArcWeight's terms, the k best paths are `shortest_path(n, paths="all")`
and the k best distinct words are `shortest_path(n, unique=True)`. Neither
ranks a word by its total weight over all its paths, which is
`n_best_strings`; a string graph variable's `best` ranks by that total,
summing each word's paths from this search.
"""

from __future__ import annotations

import heapq
from collections.abc import Collection, Mapping, Sequence
from fractions import Fraction
from math import isfinite, isnan

from quivers._values import ValueModel
from quivers.core.relations._cyclic import _components
from quivers.core.relations.queries import RelationLimitError
from quivers.core.relations.topology import Words

type Units = tuple[tuple[int, int], ...]
"""The units a slot counts, as ``(unit, exponent)`` pairs."""

type _Counts = dict[int, int]
type _Suffix = tuple[Fraction, int, Words, _Counts, tuple[int, ...], int]
type _Key = tuple[
    Fraction,
    int,
    tuple[tuple[int, tuple[int, ...]], ...],
    tuple[tuple[int, int], ...],
    int,
    tuple[int, ...],
]


class RankedPath(ValueModel):
    """An accepting path of a ranked graph.

    Parameters
    ----------
    arcs : tuple of int
        The arcs in order from the start state.
    final : int
        The state whose final weight ends the path.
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
    words: Words,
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


def ranking_work(
    states: int,
    start: int,
    sources: Sequence[int],
    targets: Sequence[int],
    finals: Collection[int],
    k: int,
) -> int:
    """A bound on the work of `GraphRanking.ranked` for the first `k` paths.

    The bound reads only the graph, so it holds at every weight. A state's
    ways on are its arcs and, when it is final, its final weight; let w be
    their number. Finding the best suffixes relaxes each way on once in a
    component without an internal arc, and at most ``|C| + 2`` times in a
    component C with one (a first pass and at most ``|C| + 1`` Bellman-Ford
    passes). Sorting the ways on compares at most ``w * bitlen(w)`` pairs.
    The search takes queue entries in ranking order of the path each one
    completes, and so takes entries only for the first `k` paths, one per
    arc and one for the final weight: in an acyclic graph with at most L
    arcs on an accepting path, at most ``k * (L + 1)`` entries. In any
    graph a state is reached by at most `k` prefixes (a start no arc
    enters by one), and each prefix takes at most w entries. The bound is for ranked
    paths, not distinct words.

    Parameters
    ----------
    states : int
        The number of states.
    start : int
        The start state.
    sources, targets : Sequence of int
        The source and target state of every arc.
    finals : Collection of int
        The final states.
    k : int
        The number of paths.

    Returns
    -------
    int
        The relaxations, comparisons, and queue entries taken, together.
    """
    outgoing: list[list[int]] = [[] for _ in range(states)]
    incoming: list[list[int]] = [[] for _ in range(states)]
    for source, target in zip(sources, targets, strict=True):
        outgoing[source].append(target)
        incoming[target].append(source)
    ways = [len(outgoing[state]) + int(state in finals) for state in range(states)]
    edges = [tuple((target, 0) for target in row) for row in outgoing]
    components = list(_components(edges, incoming, set(range(states))))
    work = 0
    cyclic = False
    for members in components:
        inside = set(members)
        internal = any(
            target in inside for state in members for target in outgoing[state]
        )
        cyclic = cyclic or internal
        passes = len(members) + 2 if internal else 1
        work += sum(
            ways[state] * (passes + ways[state].bit_length()) for state in members
        )
    # the start is reached by the empty prefix alone unless an arc enters it
    starts = k if incoming[start] else 1
    reached = starts * ways[start] + k * (sum(ways) - ways[start])
    if cyclic:
        return work + reached
    # the most arcs on an accepting path from each state, sinks first
    longest: list[int | None] = [None] * states
    for members in reversed(components):
        (state,) = members
        lengths = [
            1 + length
            for target in outgoing[state]
            if (length := longest[target]) is not None
        ]
        if state in finals:
            lengths.append(0)
        longest[state] = max(lengths, default=None)
    length = longest[start]
    if length is None:
        return work
    return work + min(reached, k * (length + 1))


class GraphRanking:
    """The accepting paths of a weighted graph at fixed weights, ranked.

    Parameters
    ----------
    states : int
        The number of states.
    start : int
        The start state.
    sources, targets : Sequence of int
        The source and target state of every arc.
    arc_slots : Sequence of Sequence of int
        The slots every arc reads; a slot past the last unit-bearing slot
        weighs one and counts nothing.
    arc_words : Sequence of Words
        What every arc writes on each free tape: a symbol or nothing.
    finals : Mapping of int to Sequence of int
        The slots the final weight of every final state reads.
    values : Sequence of float
        The weight of every unit: log weights when `log`, values otherwise.
    log : bool
        Whether the weights are log weights.
    tapes : int
        The number of free tapes.
    units : Sequence of Units or None
        The units each slot is the product of, with their exponents; None
        makes each slot its own unit, so `values` are the slot weights.

    Raises
    ------
    ValueError
        If a cycle has weight above one, so that no path has maximum
        weight, or a weight is not a number.
    """

    def __init__(
        self,
        states: int,
        start: int,
        sources: Sequence[int],
        targets: Sequence[int],
        arc_slots: Sequence[Sequence[int]],
        arc_words: Sequence[Words],
        finals: Mapping[int, Sequence[int]],
        values: Sequence[float],
        log: bool,
        tapes: int,
        units: Sequence[Units] | None = None,
    ) -> None:
        self.log = log
        self.start = start
        exact = [self._value(float(value)) for value in values]
        counted: Sequence[Units] = (
            [((index, 1),) for index in range(len(exact))] if units is None else units
        )
        self.arcs: list[tuple[Fraction, int, Words, _Counts, int] | None] = []
        for row, words, target in zip(arc_slots, arc_words, targets, strict=True):
            weight, uses, counts = self._product(row, exact, counted)
            self.arcs.append(
                None if weight is None else (weight, uses, words, counts, target)
            )
        self.finals: dict[int, tuple[Fraction, int, _Counts]] = {}
        for state, row in finals.items():
            weight, uses, counts = self._product(row, exact, counted)
            if weight is not None:
                self.finals[state] = (weight, uses, counts)
        self.empty: Words = tuple(() for _ in range(tapes))
        self.outgoing: list[list[int]] = [[] for _ in range(states)]
        incoming: list[list[int]] = [[] for _ in range(states)]
        for arc, (source, target) in enumerate(zip(sources, targets, strict=True)):
            self.outgoing[source].append(arc)
            incoming[target].append(source)
        edges = [
            tuple((targets[arc], arc) for arc in self.outgoing[state])
            for state in range(states)
        ]
        # components from the sources first, so the sinks are solved first
        # when they are walked in reverse
        components = list(_components(edges, incoming, set(range(states))))
        self.suffix = self._suffixes(components)
        self.options = self._options()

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
        row: Sequence[int],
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

    def _suffixes(self, components: list[tuple[int, ...]]) -> list[_Suffix | None]:
        """The best suffix from every state, by components from the sinks.

        Parameters
        ----------
        components : list of tuple of int
            The strongly connected components in topological order.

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
        size = len(self.outgoing)
        best: list[_Suffix | None] = [None] * size
        keys: list[_Key | None] = [None] * size
        component_of = [0] * size
        for index, members in enumerate(components):
            for state in members:
                component_of[state] = index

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
        for component in reversed(range(len(components))):
            members = components[component]
            internal = False
            for state in members:
                relax(state, self._stop(state))
                for arc in self.outgoing[state]:
                    target = targets[arc]
                    if target is not None and component_of[target] == component:
                        internal = True
                        continue
                    if target is None:
                        continue
                    rest = best[target]
                    if rest is not None:
                        relax(state, self._through(arc, rest))
            if not internal:
                continue
            for _ in range(len(members) + 1):
                changed = False
                for state in members:
                    for arc in self.outgoing[state]:
                        target = targets[arc]
                        if target is None or component_of[target] != component:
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

    def best(self) -> RankedPath:
        """The first path in the ranking.

        Returns
        -------
        RankedPath
            The best path.

        Raises
        ------
        ValueError
            If no accepting path has positive weight.
        """
        found = self.suffix[self.start]
        if found is None:
            raise ValueError("no accepting path of the observation has positive weight")
        return RankedPath(arcs=found[4], final=found[5])

    def _options(self) -> list[list[tuple[_Key, int | None, _Suffix]]]:
        """Every state's ways on, sorted by the best path through each.

        A way on is the state's final weight or one of its arcs, and its
        best completion is the final weight alone or the arc followed by
        the best suffix from its target. Since the order survives a common
        prefix, these completions rank every prefix's continuations alike.

        Returns
        -------
        list
            For each state, ``(key, arc or None, completion)`` triples in
            ranking order; None marks the final weight.
        """
        options: list[list[tuple[_Key, int | None, _Suffix]]] = []
        for state, outgoing in enumerate(self.outgoing):
            found: list[tuple[_Key, int | None, _Suffix]] = []
            stop = self._stop(state)
            if stop is not None:
                found.append((self._rank(stop), None, stop))
            for arc in outgoing:
                data = self.arcs[arc]
                if data is None:
                    continue
                rest = self.suffix[data[4]]
                if rest is None:
                    continue
                through = self._through(arc, rest)
                if through is not None:
                    found.append((self._rank(through), arc, through))
            found.sort(key=lambda option: option[0])
            options.append(found)
        return options

    def _joined(self, prefix: _Suffix, suffix: _Suffix) -> _Key:
        """The key of a prefix followed by a suffix from its last state.

        Parameters
        ----------
        prefix : tuple
            A path from the start, as (weight, uses, words, counts, arcs,
            state).
        suffix : tuple
            A path from that state to a final weight.

        Returns
        -------
        tuple
            The key of the whole path.
        """
        weight, uses, words, counts, arcs, _ = prefix
        s_weight, s_uses, s_words, s_counts, s_arcs, _ = suffix
        return _key(
            self._times(weight, s_weight),
            uses + s_uses,
            tuple(a + b for a, b in zip(words, s_words, strict=True)),
            _merge(counts, s_counts),
            arcs + s_arcs,
        )

    def ranked(
        self, k: int, distinct: bool = False, max_work: int | None = None
    ) -> tuple[RankedPath, ...]:
        """The first `k` paths of the ranking, or of distinct words.

        A queue entry is a prefix with one of its last state's ways on,
        keyed by the best path through both. Taking an entry queues the
        next way on of the same prefix and, for an arc, the first way on
        of the longer prefix, so the work grows with `k` and not with the
        number of arcs leaving a state.

        Parameters
        ----------
        k : int
            The number of paths; fewer are returned when fewer exist.
        distinct : bool
            Whether to return the best path of each of the `k` best distinct
            words (words on the free tapes), ranked by that path.
        max_work : int or None
            The most entries taken from the search queue.

        Returns
        -------
        tuple of RankedPath
            The paths in ranking order.

        Raises
        ------
        ValueError
            If `k` is negative.
        RelationLimitError
            If the search takes more than `max_work` entries.
        """
        if k < 0:
            raise ValueError("the number of ranked paths must be nonnegative")
        if k == 0 or self.suffix[self.start] is None:
            return ()
        one = Fraction(0) if self.log else Fraction(1)
        # an entry: its key, a tie counter, the prefix (weight, uses, words,
        # counts, arcs, state), and the index of the way on at its state
        queue: list[tuple[_Key, int, _Suffix, int]] = []
        counter = 0

        def push(prefix: _Suffix, index: int) -> None:
            nonlocal counter
            options = self.options[prefix[5]]
            if index < len(options):
                key = self._joined(prefix, options[index][2])
                heapq.heappush(queue, (key, counter, prefix, index))
                counter += 1

        def arrive(prefix: _Suffix) -> bool:
            # prefixes reach a state in ranking order, so a state needs at
            # most k of them, and one prefix per words for distinct words
            state, words = prefix[5], prefix[2]
            if distinct:
                if (state, words) in reached:
                    return False
                reached.add((state, words))
                return True
            arrivals[state] = arrivals.get(state, 0) + 1
            return arrivals[state] <= k

        arrivals: dict[int, int] = {}
        reached: set[tuple[int, Words]] = set()
        seen: set[Words] = set()
        result: list[RankedPath] = []
        start: _Suffix = (one, 0, self.empty, {}, (), self.start)
        arrive(start)
        push(start, 0)
        work = 0
        while queue and len(result) < k:
            _, _, prefix, index = heapq.heappop(queue)
            work += 1
            if max_work is not None and work > max_work:
                raise RelationLimitError("path ranking exceeds max_work")
            push(prefix, index + 1)
            weight, uses, words, counts, arcs, state = prefix
            _, arc, _ = self.options[state][index]
            if arc is None:
                if distinct:
                    if words in seen:
                        continue
                    seen.add(words)
                result.append(RankedPath(arcs=arcs, final=state))
                continue
            data = self.arcs[arc]
            assert data is not None
            a_weight, a_uses, a_words, a_counts, target = data
            longer: _Suffix = (
                self._times(weight, a_weight),
                uses + a_uses,
                tuple(x + y for x, y in zip(words, a_words, strict=True))
                if a_words
                else words,
                _merge(counts, a_counts),
                (*arcs, arc),
                target,
            )
            if arrive(longer):
                push(longer, 0)
        return tuple(result)


__all__ = ["GraphRanking", "RankedPath", "Units", "Words", "ranking_work"]
