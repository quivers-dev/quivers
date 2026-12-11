"""A path-enumeration oracle for weighted relations, sharing no code with the engine.

The oracle reads a relation in its authored form: a primitive relation's
states, arcs, boundary marks, and weight names, or a recipe of operations
over other relations. It enumerates accepting paths at fully observed
words by depth-first search over a primitive's arcs, and it applies each
operation by its textbook definition on explicit path sets: a composition
pairs the paths of its operands that agree on the shared word, a closure
concatenates paths, and so on. A tape that is not observed is summed over
every word up to a declared length.

A path is the number of uses of each weight name, boundary marks included,
and its word on every tape. Its weight is the product of each weight raised
to its uses, so the oracle evaluates sums, maxima, expectations, and
entropies either exactly in `fractions.Fraction` (real weights) or in
floating point (`math.log` for log weights). Nothing here knows about
observation graphs, plans, epsilon filters, or semiring closures; every
infinite sum is truncated at the declared bounds, and a caller chooses
weights whose omitted mass is below its tolerance.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
from itertools import product
from math import exp, log

type Word = tuple[int, ...]
type Uses = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Path:
    """One accepting path: its uses of each weight name and its words.

    Parameters
    ----------
    uses : tuple of pairs
        Each weight name with its number of uses, sorted by name.
    words : tuple of Word
        The word on every tape of the relation, in tape order.
    arcs : tuple of int
        For a path of a primitive relation, the arcs it traverses, by
        their position in the declaration; empty for a derived relation.
    """

    uses: Uses
    words: tuple[Word, ...]
    arcs: tuple[int, ...] = ()


def merge(*uses: Uses) -> Uses:
    """Add the uses of several paths.

    Parameters
    ----------
    *uses : Uses
        The uses of each part of a path.

    Returns
    -------
    Uses
        The total uses, sorted by name.
    """
    total: Counter[str] = Counter()
    for item in uses:
        total.update(dict(item))
    return tuple(sorted((name, count) for name, count in total.items() if count))


def words_up_to(alphabet: int, length: int) -> Iterator[Word]:
    """Every word over an alphabet up to a length, shortest first.

    Parameters
    ----------
    alphabet : int
        The number of symbols.
    length : int
        The longest word.

    Yields
    ------
    Word
        Each word once.
    """
    for size in range(length + 1):
        yield from product(range(alphabet), repeat=size)


@dataclass(frozen=True)
class Relation:
    """A relation in authored form: a primitive machine or a recipe.

    Parameters
    ----------
    operation : str
        ``"primitive"`` or the name of a relation operation.
    operands : tuple of Relation
        The operands of an operation, in order.
    alphabets : tuple of int
        The number of symbols of each result tape.
    inputs : int
        The number of leading input tapes of the result.
    arcs : tuple
        A primitive's ``(source, target, labels, weight name)`` records,
        with None for epsilon.
    initial, final : tuple
        A primitive's ``(state, weight name)`` marks.
    positions : tuple of int
        The tapes an operation names.
    word : Word or None
        The fixed word of a conditioning.
    keep_shared : bool
        Whether a join keeps its shared tape.
    """

    operation: str
    operands: tuple[Relation, ...] = ()
    alphabets: tuple[int, ...] = ()
    inputs: int = 0
    arcs: tuple[tuple[int, int, tuple[int | None, ...], str], ...] = ()
    initial: tuple[tuple[int, str], ...] = ()
    final: tuple[tuple[int, str], ...] = ()
    positions: tuple[int, ...] = ()
    word: Word | None = None
    keep_shared: bool = False
    layout: tuple[tuple[int, int], ...] = field(default=(), compare=False)


def primitive(
    alphabets: Sequence[int],
    inputs: int,
    arcs: Iterable[tuple[int, int, tuple[int | None, ...], str]],
    initial: Iterable[tuple[int, str]],
    final: Iterable[tuple[int, str]],
) -> Relation:
    """A primitive relation from its states, arcs, and boundary marks.

    Parameters
    ----------
    alphabets : sequence of int
        The number of symbols on each tape.
    inputs : int
        The number of leading input tapes.
    arcs : iterable
        ``(source, target, labels, weight name)``, labels None for epsilon.
    initial, final : iterable
        ``(state, weight name)`` marks.

    Returns
    -------
    Relation
        The relation.
    """
    return Relation(
        "primitive",
        alphabets=tuple(alphabets),
        inputs=inputs,
        arcs=tuple(arcs),
        initial=tuple(initial),
        final=tuple(final),
    )


def operation(
    name: str,
    *operands: Relation,
    positions: tuple[int, ...] = (),
    word: Word | None = None,
    keep_shared: bool = False,
) -> Relation:
    """A relation built by an operation, with its result tapes.

    Parameters
    ----------
    name : str
        One of compose, join, intersect, union, concatenate, invert,
        project, condition, trim, closure, auto_intersect.
    *operands : Relation
        The operands in order.
    positions : tuple of int
        The tapes the operation names: the retained tapes of a
        projection, the fixed tape of a conditioning, the shared tapes of
        a join, the equal tapes of an auto-intersection.
    word : Word or None
        The fixed word of a conditioning.
    keep_shared : bool
        Whether a join keeps its shared tape.

    Returns
    -------
    Relation
        The relation.
    """
    first = operands[0]
    count = len(first.alphabets)
    layout: tuple[tuple[int, int], ...] = ()
    if name == "compose":
        alphabets = (first.alphabets[0], operands[1].alphabets[1])
        inputs = 1
    elif name in ("join", "intersect"):
        left, right = operands
        shared = (0, 0) if name == "intersect" else positions
        keep = keep_shared or name == "intersect"
        ins, outs = [], []
        for side, source in enumerate((left, right)):
            for tape in range(len(source.alphabets)):
                if (side == 0 and tape == shared[0] and not keep) or (
                    side == 1 and tape == shared[1]
                ):
                    continue
                (ins if tape < source.inputs else outs).append((side, tape))
        layout = (*ins, *outs)
        alphabets = tuple(operands[side].alphabets[tape] for side, tape in layout)
        inputs = len(ins)
        positions = shared
    elif name == "invert":
        order = (*range(first.inputs, count), *range(first.inputs))
        alphabets = tuple(first.alphabets[tape] for tape in order)
        inputs = count - first.inputs
    elif name == "project":
        alphabets = tuple(first.alphabets[tape] for tape in positions)
        inputs = sum(tape < first.inputs for tape in positions)
    elif name == "condition":
        kept = tuple(tape for tape in range(count) if tape != positions[0])
        alphabets = tuple(first.alphabets[tape] for tape in kept)
        inputs = sum(tape < first.inputs for tape in kept)
    else:
        alphabets = first.alphabets
        inputs = first.inputs
    return Relation(
        name,
        operands=operands,
        alphabets=alphabets,
        inputs=inputs,
        positions=positions,
        word=word,
        keep_shared=keep_shared,
        layout=layout,
    )


@dataclass
class Oracle:
    """Enumerate the accepting paths of relations at observed words.

    Parameters
    ----------
    hidden : int
        The longest word summed over on a tape an operation hides (the
        shared tape of a composition, an erased tape of a projection).
    depth : int
        The most paths a closure concatenates.
    """

    hidden: int = 2
    depth: int = 6

    def __post_init__(self) -> None:
        self._cache: dict[tuple[Relation, tuple[Word, ...], int], list[Path]] = {}

    def paths(self, relation: Relation, words: tuple[Word, ...]) -> list[Path]:
        """Every accepting path of a relation at fully observed words.

        Parameters
        ----------
        relation : Relation
            The relation.
        words : tuple of Word
            One word per tape.

        Returns
        -------
        list of Path
            Each path once; distinct paths with equal uses and words are
            listed separately.
        """
        return self._paths(relation, words, self.depth)

    def observe(
        self,
        relation: Relation,
        observed: Sequence[Word | None],
        bounds: Sequence[int],
    ) -> list[Path]:
        """The paths at observations, summing an unobserved tape over words.

        Parameters
        ----------
        relation : Relation
            The relation.
        observed : sequence of Word or None
            One word per tape, or None for an unobserved tape.
        bounds : sequence of int
            The longest word enumerated on each unobserved tape.

        Returns
        -------
        list of Path
            The paths whose words agree with every observed tape.
        """
        choices = [
            [word] if word is not None else list(words_up_to(size, bound))
            for word, size, bound in zip(
                observed, relation.alphabets, bounds, strict=True
            )
        ]
        return [
            path for words in product(*choices) for path in self.paths(relation, words)
        ]

    def _paths(
        self, relation: Relation, words: tuple[Word, ...], depth: int
    ) -> list[Path]:
        key = (relation, words, depth)
        if key not in self._cache:
            self._cache[key] = self._enumerate(relation, words, depth)
        return self._cache[key]

    def _enumerate(
        self, relation: Relation, words: tuple[Word, ...], depth: int
    ) -> list[Path]:
        name = relation.operation
        operands = relation.operands
        if name == "primitive":
            return _primitive(relation, words)
        if name == "trim":
            return self._paths(operands[0], words, depth)
        if name == "union":
            return self._paths(operands[0], words, depth) + self._paths(
                operands[1], words, depth
            )
        if name == "invert":
            source = operands[0]
            count = len(words)
            outputs = count - source.inputs
            original = (*words[outputs:], *words[:outputs])
            return [
                Path(path.uses, words) for path in self._paths(source, original, depth)
            ]
        if name == "project":
            source = operands[0]
            erased = [
                tape
                for tape in range(len(source.alphabets))
                if tape not in relation.positions
            ]
            found = []
            for hidden in product(
                *(
                    list(words_up_to(source.alphabets[tape], self.hidden))
                    for tape in erased
                )
            ):
                full: list[Word] = [()] * len(source.alphabets)
                for tape, word in zip(relation.positions, words, strict=True):
                    full[tape] = word
                for tape, word in zip(erased, hidden, strict=True):
                    full[tape] = word
                found.extend(
                    Path(path.uses, words)
                    for path in self._paths(source, tuple(full), depth)
                )
            return found
        if name == "condition":
            source = operands[0]
            full = list(words)
            assert relation.word is not None
            full.insert(relation.positions[0], relation.word)
            return [
                Path(path.uses, words)
                for path in self._paths(source, tuple(full), depth)
            ]
        if name == "auto_intersect":
            first, second = relation.positions
            if words[first] != words[second]:
                return []
            return self._paths(operands[0], words, depth)
        if name == "compose":
            left, right = operands
            return [
                Path(merge(first.uses, second.uses), words)
                for middle in words_up_to(left.alphabets[1], self.hidden)
                for first in self._paths(left, (words[0], middle), depth)
                for second in self._paths(right, (middle, words[1]), depth)
            ]
        if name in ("join", "intersect"):
            return self._join(relation, words, depth)
        if name == "concatenate":
            left, right = operands
            found = []
            for cuts in product(*(range(len(word) + 1) for word in words)):
                heads = tuple(word[:cut] for word, cut in zip(words, cuts, strict=True))
                tails = tuple(word[cut:] for word, cut in zip(words, cuts, strict=True))
                found.extend(
                    Path(merge(first.uses, second.uses), words)
                    for first in self._paths(left, heads, depth)
                    for second in self._paths(right, tails, depth)
                )
            return found
        if name == "closure":
            return self._closure(operands[0], words, depth)
        raise ValueError(f"the oracle has no definition of {name!r}")

    def _join(
        self, relation: Relation, words: tuple[Word, ...], depth: int
    ) -> list[Path]:
        left, right = relation.operands
        shared_left, shared_right = relation.positions
        placed: list[dict[int, Word]] = [{}, {}]
        for (side, tape), word in zip(relation.layout, words, strict=True):
            placed[side][tape] = word
        if shared_left in placed[0]:
            candidates = [placed[0][shared_left]]
        else:
            candidates = list(words_up_to(left.alphabets[shared_left], self.hidden))
        found = []
        for shared in candidates:
            left_words = tuple(
                shared if tape == shared_left else placed[0][tape]
                for tape in range(len(left.alphabets))
            )
            right_words = tuple(
                shared if tape == shared_right else placed[1][tape]
                for tape in range(len(right.alphabets))
            )
            found.extend(
                Path(merge(first.uses, second.uses), words)
                for first in self._paths(left, left_words, depth)
                for second in self._paths(right, right_words, depth)
            )
        return found

    def _closure(
        self, source: Relation, words: tuple[Word, ...], depth: int
    ) -> list[Path]:
        found = [Path((), words)] if all(not word for word in words) else []
        if depth == 0:
            return found
        for cuts in product(*(range(len(word) + 1) for word in words)):
            heads = tuple(word[:cut] for word, cut in zip(words, cuts, strict=True))
            tails = tuple(word[cut:] for word, cut in zip(words, cuts, strict=True))
            for first in self._paths(source, heads, depth):
                found.extend(
                    Path(merge(first.uses, rest.uses), words)
                    for rest in self._paths(
                        Relation("closure", (source,), source.alphabets, source.inputs),
                        tails,
                        depth - 1,
                    )
                )
        return found


@cache
def _primitive_index(
    relation: Relation,
) -> dict[int, tuple[tuple[int, int, tuple[int | None, ...], str], ...]]:
    outgoing: dict[int, list[tuple[int, int, tuple[int | None, ...], str]]] = {}
    for arc, (source, target, labels, weight) in enumerate(relation.arcs):
        outgoing.setdefault(source, []).append((arc, target, labels, weight))
    return {state: tuple(arcs) for state, arcs in outgoing.items()}


def _primitive(relation: Relation, words: tuple[Word, ...]) -> list[Path]:
    """Depth-first search over a primitive's arcs, consuming the observed words.

    Every arc must consume a symbol on some tape or the search would not
    end; an arc that is epsilon on every tape is refused.
    """
    if any(all(label is None for label in labels) for _, _, labels, _ in relation.arcs):
        raise ValueError("the oracle needs every arc to consume a symbol")
    outgoing = _primitive_index(relation)
    finals: dict[int, list[str]] = {}
    for state, weight in relation.final:
        finals.setdefault(state, []).append(weight)
    found: list[Path] = []

    def walk(
        state: int,
        offsets: tuple[int, ...],
        used: tuple[str, ...],
        arcs: tuple[int, ...],
    ) -> None:
        if all(offset == len(word) for offset, word in zip(offsets, words)):
            for weight in finals.get(state, ()):
                uses = merge(tuple(Counter((*used, weight)).items()))
                found.append(Path(uses, words, arcs))
        for arc, target, labels, weight in outgoing.get(state, ()):
            advanced = list(offsets)
            for tape, label in enumerate(labels):
                if label is None:
                    continue
                if (
                    offsets[tape] == len(words[tape])
                    or words[tape][offsets[tape]] != label
                ):
                    break
                advanced[tape] += 1
            else:
                walk(target, tuple(advanced), (*used, weight), (*arcs, arc))

    for state, weight in relation.initial:
        walk(state, (0,) * len(words), (weight,), ())
    return found


def exact_weight(path: Path, values: Mapping[str, Fraction]) -> Fraction:
    """The weight of a path in exact real arithmetic.

    Parameters
    ----------
    path : Path
        The path.
    values : mapping of str to Fraction
        The real value of each weight name.

    Returns
    -------
    Fraction
        The product of each weight raised to its uses.
    """
    total = Fraction(1)
    for name, count in path.uses:
        total *= values[name] ** count
    return total


def log_weight(path: Path, logs: Mapping[str, float]) -> float:
    """The log weight of a path.

    Parameters
    ----------
    path : Path
        The path.
    logs : mapping of str to float
        The log value of each weight name.

    Returns
    -------
    float
        The sum of each log weight times its uses.
    """
    return sum(count * logs[name] for name, count in path.uses)


@dataclass(frozen=True)
class Summary:
    """The statistics of a path law that the generated queries report.

    Parameters
    ----------
    total : float
        The sum of the path weights.
    counts : dict of str to float
        The expected uses of each weight name under the normalized law.
    entropy : float
        The entropy of the normalized law in nats.
    best : float
        The largest path weight.
    arcs : dict of int to float
        The expected traversals of each arc of a primitive relation.
    law : dict
        The normalized probability of each tuple of words.
    """

    total: float
    counts: dict[str, float]
    entropy: float
    best: float
    arcs: dict[int, float]
    law: dict[tuple[Word, ...], float]


def summarize(paths: Sequence[Path], values: Mapping[str, float]) -> Summary:
    """Summarize a list of paths at real weights, in floating point.

    Parameters
    ----------
    paths : sequence of Path
        The paths.
    values : mapping of str to float
        The real value of each weight name (positive).

    Returns
    -------
    Summary
        The statistics of the normalized path law.
    """
    logs = {name: log(value) for name, value in values.items() if value > 0}
    weights = [
        exp(log_weight(path, logs))
        if all(name in logs for name, _ in path.uses)
        else 0.0
        for path in paths
    ]
    total = sum(weights)
    counts: Counter[str] = Counter()
    law: Counter[tuple[Word, ...]] = Counter()
    arcs: Counter[int] = Counter()
    for path, weight in zip(paths, weights, strict=True):
        for name, count in path.uses:
            counts[name] += count * weight / total
        for arc in path.arcs:
            arcs[arc] += weight / total
        law[path.words] += weight / total
    entropy = -sum(w / total * log(w / total) for w in weights if w > 0)
    return Summary(total, dict(counts), entropy, max(weights), dict(arcs), dict(law))


def exact_total(paths: Sequence[Path], values: Mapping[str, Fraction]) -> Fraction:
    """The exact sum of the path weights.

    Parameters
    ----------
    paths : sequence of Path
        The paths.
    values : mapping of str to Fraction
        The exact value of each weight name.

    Returns
    -------
    Fraction
        The sum.
    """
    return sum((exact_weight(path, values) for path in paths), Fraction(0))


def from_authored(spec: object) -> Relation:
    """Read a relation from its authored specification.

    Only the authored data is read: a primitive's tapes, arcs, marks, and
    weight names, and a recipe's operation, operands, and arguments.

    Parameters
    ----------
    spec : object
        A `RationalRelationSpec`, `ComposedRelationSpec`,
        `UnaryRelationTransformSpec`, `BinaryRelationTransformSpec`, or
        `RelationCascadeSpec`.

    Returns
    -------
    Relation
        The same relation in the oracle's form.
    """
    kind = type(spec).__name__
    if kind == "RationalRelationSpec":
        names = spec.weight_names  # type: ignore[attr-defined]
        return primitive(
            [size for _, size in spec.tapes],  # type: ignore[attr-defined]
            spec.input_tapes,  # type: ignore[attr-defined]
            [
                (source, target, tuple(labels), names[slot])
                for source, target, labels, slot in spec.arcs  # type: ignore[attr-defined]
            ],
            [(state, names[slot]) for state, slot in spec.initial],  # type: ignore[attr-defined]
            [(state, names[slot]) for state, slot in spec.final],  # type: ignore[attr-defined]
        )
    if kind == "ComposedRelationSpec":
        return operation(
            "compose",
            from_authored(spec.left),  # type: ignore[attr-defined]
            from_authored(spec.right),  # type: ignore[attr-defined]
        )
    if kind == "UnaryRelationTransformSpec":
        return operation(
            spec.operation,  # type: ignore[attr-defined]
            from_authored(spec.source),  # type: ignore[attr-defined]
            positions=tuple(spec.positions),  # type: ignore[attr-defined]
            word=spec.word,  # type: ignore[attr-defined]
        )
    if kind == "BinaryRelationTransformSpec":
        return operation(
            spec.operation,  # type: ignore[attr-defined]
            from_authored(spec.left),  # type: ignore[attr-defined]
            from_authored(spec.right),  # type: ignore[attr-defined]
            positions=tuple(spec.shared_tapes or ()),  # type: ignore[attr-defined]
            keep_shared=spec.keep_shared,  # type: ignore[attr-defined]
        )
    if kind == "RelationCascadeSpec":
        built: list[Relation] = []
        for step in spec.steps:  # type: ignore[attr-defined]
            if step.primitive is not None:
                built.append(from_authored(step.primitive))
                continue
            built.append(
                operation(
                    step.operation,
                    *(built[index] for index in step.operands),
                    positions=tuple(step.positions),
                    word=step.word,
                    keep_shared=step.keep_shared,
                )
            )
        return built[-1]
    raise TypeError(f"the oracle cannot read a {kind}")


__all__ = [
    "Oracle",
    "Path",
    "Relation",
    "Summary",
    "exact_total",
    "exact_weight",
    "from_authored",
    "log_weight",
    "merge",
    "operation",
    "primitive",
    "summarize",
    "words_up_to",
]
