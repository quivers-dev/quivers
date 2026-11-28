"""Rank adaptive string features and bound their explicit workspace."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter

from quivers.core.relations.queries import RelationLimitError


type _Word = tuple[int, ...]
type _Ngram = tuple[int, ...]
type _Origin = tuple[int, int]
type _RankKey = tuple[int, int]

_START = -1
_STOP = -2


@dataclass(slots=True)
class _FeatureWork:
    max_work: int | None = None
    max_cells: int | None = None
    windows: int = 0
    prefix_probes: int = 0
    count_symbols: int = 0
    witness_symbols: int = 0
    retained_symbols: int = 0
    peak_cells: int = 0

    def charge(
        self, *, windows: int = 0, probes: int = 0, counts: int = 0, witness: int = 0
    ) -> None:
        total = (
            self.windows
            + self.prefix_probes
            + self.count_symbols
            + self.witness_symbols
            + windows
            + probes
            + counts
            + witness
        )
        if self.max_work is not None and total > self.max_work:
            raise RelationLimitError("alignment features exceed max_feature_work")
        self.windows += windows
        self.prefix_probes += probes
        self.count_symbols += counts
        self.witness_symbols += witness

    def reserve(self, scratch_cells: int) -> None:
        cells = self.retained_symbols + scratch_cells
        if self.max_cells is not None and cells > self.max_cells:
            raise RelationLimitError("alignment features exceed max_feature_cells")
        self.peak_cells = max(self.peak_cells, cells)


def _rank_windows(
    words: tuple[_Word, ...],
    previous: tuple[list[int], ...],
    widths: tuple[int, ...],
    order: int,
) -> tuple[tuple[list[int], ...], list[_RankKey], list[_Origin | None]]:
    occurrences = sorted(
        (previous[owner][offset], word[offset + order - 1], owner, offset)
        for owner, (word, width) in enumerate(zip(words, widths, strict=True))
        for offset in range(width)
    )
    ranks = tuple([0] * width for width in widths)
    keys: list[_RankKey] = []
    different: list[_Origin | None] = []
    prefix_key = itemgetter(0, 1)
    for rank, (key, block) in enumerate(groupby(occurrences, prefix_key)):
        # A missing owner has count zero. Each observed owner has a positive
        # count, and its rows are consecutive in the same prefix run.
        first_count = None
        first_origin = None
        owners = 0
        unequal = False
        for owner, positions in groupby(block, itemgetter(2)):
            owners += 1
            count = 0
            for _, _, _, offset in positions:
                if first_origin is None:
                    first_origin = owner, offset
                ranks[owner][offset] = rank
                count += 1
            if first_count is None:
                first_count = count
            else:
                unequal |= count != first_count
        keys.append(key)
        different.append(first_origin if unequal or owners < len(words) else None)
    return ranks, keys, different


def _expand(
    selected: tuple[_Word, ...],
    active: set[_Ngram],
    max_order: int,
    work: _FeatureWork,
) -> _Ngram | None:
    size = sum(len(word) + 2 for word in selected)
    active_cells = 8 * len(active)
    work.reserve(6 * size + active_cells)
    lengths = tuple(len(word) + 2 for word in selected)
    words = tuple((_START, *word, _STOP) for word in selected)
    previous = tuple([0] * length for length in lengths)
    prefixes = [(gram, 0) for gram in active]
    for order in range(1, min(max_order, max(lengths)) + 1):
        widths = tuple(max(0, length - order + 1) for length in lengths)
        windows = sum(widths)
        work.charge(windows=windows, probes=len(prefixes))
        # Charge symbols and per-word rank and extent rows in 6 * size.
        # A window has one four-field sort record, list and sort slots,
        # one output rank, and at most one key, witness, and flag.
        # Eight slots cover the old and new two-field active prefix records.
        work.reserve(6 * size + 16 * windows + active_cells + order)
        previous, keys, different = _rank_windows(words, previous, widths, order)
        blocked = bytearray(len(keys))
        next_prefixes = []
        for gram, rank in prefixes:
            key = rank, gram[order - 1]
            new = bisect_left(keys, key)
            if new < len(keys) and keys[new] == key:
                if len(gram) == order:
                    blocked[new] = 1
                else:
                    next_prefixes.append((gram, new))
        for rank, representative in enumerate(different):
            if representative is not None and not blocked[rank]:
                owner, offset = representative
                return words[owner][offset : offset + order]
        prefixes = next_prefixes
        del keys, different, blocked
    return None


def _feature_counts(
    words: tuple[_Word, ...],
    features: Collection[_Ngram],
    work: _FeatureWork,
    *,
    verifying: bool = False,
) -> tuple[dict[_Ngram, int], ...]:
    if not features:
        return tuple({} for _ in words)
    # The direct word counts are independent of the decoder's automaton
    # and of the incremental ranks used to select candidates.
    retained_output = 3 * len(features) + (2 * len(features) + 2) * len(words)
    work.reserve(retained_output)
    by_length: dict[int, list[_Ngram]] = defaultdict(list)
    for gram in features:
        by_length[len(gram)].append(gram)

    result = []
    for word in words:
        work.reserve(retained_output + len(word) + 2)
        extended = (_START, *word, _STOP)
        row = {}
        for length, group in by_length.items():
            windows = max(0, len(extended) - length + 1)
            visits = length * (windows + len(group))
            if verifying:
                work.charge(witness=visits)
            else:
                work.charge(counts=visits)
            work.reserve(retained_output + len(extended) + windows * (2 + length))
            counts = Counter(
                extended[offset : offset + length] for offset in range(windows)
            )
            row.update((gram, counts[gram]) for gram in group)
            del counts
        result.append(row)
    return tuple(result)
