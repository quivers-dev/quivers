"""Generated relation queries against brute-force enumeration of paths.

Each relation of the module below is checked on the reference machine's
foreign handler against a plain enumeration of its accepting paths: a
primitive relation's paths are enumerated from its arcs, and a derived
relation's paths are built from its operands' paths by the definition of
its operation. A path is its uses of each weight name and its word on
every tape, so the weight, the counts, the entropy, the best path, and the
law of a sampled path all follow from the list. An unobserved tape is
summed over every word up to a length that bounds the omitted mass below
the pinned tolerance.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from functools import cache
from itertools import product
from math import exp, log

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec._text_relation import _Query
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord
from quivers.qiec.module import QiecModule
from quivers.qiec.relations import RationalRelationSpec
from quivers.qiec.types import TypeApplication

_SOURCE = """
object Sigma : {a, b}

relation edit [algebra=ALGEBRA, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=copy]
    arc 0 -> 0 [labels=(1, 1), weight=copy]
    arc 0 -> 0 [labels=(0, 1), weight=sub]
    arc 0 -> 0 [labels=(1, 0), weight=sub]
    arc 0 -> 0 [labels=(0, eps), weight=del]
    arc 0 -> 0 [labels=(1, eps), weight=del]
    arc 0 -> 0 [labels=(eps, 0), weight=ins]
    arc 0 -> 0 [labels=(eps, 1), weight=ins]
    final 0 [weight=stop]

relation step [algebra=ALGEBRA, states=2]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 0), weight=keep]
    arc 0 -> 1 [labels=(1, 1), weight=keep]
    arc 0 -> 1 [labels=(0, 1), weight=flip]
    arc 0 -> 1 [labels=(1, eps), weight=drop]
    arc 0 -> 1 [labels=(eps, 0), weight=grow]
    final 1 [weight=stop]
    final 0 [weight=empty]

relation twice = compose(step, edit)
relation back = invert(step)
relation either = union(step, back)
relation then = concatenate(step, step)
relation outs = project(step, (1))
relation pairs = project(then, (1))
relation both = intersect(outs, pairs)
relation visible = project(twice, (1))
relation fixed = condition(edit, 0, (0, 1))
relation trimmed = trim(step)
relation star = closure(step)
relation linked = join(step, edit, 1, 0, keep_shared=true)
relation chain = compose(back, twice)
"""

_VALUES = {
    "one": 1.0,
    "copy": 0.6,
    "sub": 0.15,
    "del": 0.02,
    "ins": 0.01,
    "stop": 0.9,
    "keep": 0.5,
    "flip": 0.2,
    "drop": 0.1,
    "grow": 0.1,
    "empty": 0.001,
}
_LIMITS = (4096, 65536, 64)
_RELATIVE = 1e-6
"""Relative tolerance of every comparison with the truncated enumeration."""

type Word = tuple[int, ...]
type Path = tuple[tuple[tuple[str, int], ...], tuple[Word, ...]]


def _words(length: int) -> Iterator[Word]:
    """Every word over the two symbols up to a length, shortest first."""
    for size in range(length + 1):
        yield from product((0, 1), repeat=size)


@cache
def _module(algebra: str) -> tuple[QiecModule, Compiler]:
    compiler = Compiler(
        parse(_SOURCE.replace("ALGEBRA", algebra)), module_name=f"queries_{algebra}"
    )
    module = compiler.qiec_module
    assert module is not None
    return module, compiler


def _merge(*paths: Path) -> tuple[tuple[str, int], ...]:
    total: Counter[str] = Counter()
    for counts, _ in paths:
        total.update(dict(counts))
    return tuple(sorted(total.items()))


class _Enumeration:
    """The accepting paths of every relation of the module, at fixed words."""

    def __init__(self, compiler: Compiler) -> None:
        self.specs: dict[str, RationalRelationSpec] = compiler.relation_specs
        self.definitions: dict[str, Callable[[tuple[Word, ...]], list[Path]]] = {
            "edit": lambda words: self.primitive("edit", words),
            "step": lambda words: self.primitive("step", words),
            "trimmed": lambda words: self.primitive("step", words),
            "back": lambda words: self.swap(self.paths("step", words[::-1])),
            "either": lambda words: (
                self.paths("step", words) + self.paths("back", words)
            ),
            "twice": lambda words: self.compose("step", "edit", words, 1),
            "chain": lambda words: self.compose("back", "twice", words, 1),
            "then": self.concatenate,
            "outs": lambda words: self.project("step", words, 1),
            "pairs": lambda words: self.project("then", words, 2),
            "visible": lambda words: self.project("twice", words, 1),
            "both": lambda words: [
                (_merge(left, right), words)
                for left in self.paths("outs", words)
                for right in self.paths("pairs", words)
            ],
            "fixed": lambda words: [
                (counts, path_words[1:])
                for counts, path_words in self.paths("edit", ((0, 1), *words))
            ],
            "star": self.closure,
            "linked": lambda words: [
                (_merge(left, right), words)
                for left in self.paths("step", words[:2])
                for right in self.paths("edit", words[1:])
            ],
        }

    @cache  # noqa: B019
    def paths(self, name: str, words: tuple[Word, ...]) -> list[Path]:
        return self.definitions[name](words)

    def primitive(self, name: str, words: tuple[Word, ...]) -> list[Path]:
        spec = self.specs[name]
        finals = dict(spec.final)
        found: list[Path] = []

        def walk(state: int, offsets: tuple[int, ...], used: list[str]) -> None:
            if state in finals and all(
                offset == len(word) for offset, word in zip(offsets, words)
            ):
                counts = Counter(used)
                counts[spec.weight_names[finals[state]]] += 1
                found.append((tuple(sorted(counts.items())), words))
            for source, target, labels, slot in spec.arcs:
                if source != state:
                    continue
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
                    walk(target, tuple(advanced), [*used, spec.weight_names[slot]])

        for state, slot in spec.initial:
            walk(state, (0,) * len(words), [spec.weight_names[slot]])
        return found

    @staticmethod
    def swap(paths: list[Path]) -> list[Path]:
        return [(counts, words[::-1]) for counts, words in paths]

    def compose(
        self, left: str, right: str, words: tuple[Word, ...], hidden: int
    ) -> list[Path]:
        return [
            (_merge(first, second), words)
            for middle in _words(hidden)
            for first in self.paths(left, (words[0], middle))
            for second in self.paths(right, (middle, words[1]))
        ]

    def project(self, name: str, words: tuple[Word, ...], hidden: int) -> list[Path]:
        return [
            (counts, words)
            for erased in _words(hidden)
            for counts, _ in self.paths(name, (erased, *words))
        ]

    def concatenate(self, words: tuple[Word, ...]) -> list[Path]:
        source, target = words
        return [
            (_merge(first, second), words)
            for i in range(len(source) + 1)
            for j in range(len(target) + 1)
            for first in self.paths("step", (source[:i], target[:j]))
            for second in self.paths("step", (source[i:], target[j:]))
        ]

    @cache  # noqa: B019
    def closure(self, words: tuple[Word, ...], depth: int = 13) -> list[Path]:
        # a repetition of the empty path has weight `empty`, so the omitted
        # sequences beyond `depth` segments weigh at most 0.001 ** 3 relative
        # to the shortest decomposition
        source, target = words
        if depth == 0:
            return []
        found: list[Path] = [((), words)] if words == ((), ()) else []
        for i in range(len(source) + 1):
            for j in range(len(target) + 1):
                for first in self.paths("step", (source[:i], target[:j])):
                    for rest in self.closure((source[i:], target[j:]), depth - 1):
                        found.append((_merge(first, rest), words))
        return found


@cache
def _enumeration(algebra: str) -> _Enumeration:
    return _Enumeration(_module(algebra)[1])


def _log_weight(counts: tuple[tuple[str, int], ...]) -> float:
    return sum(count * log(_VALUES[name]) for name, count in counts)


def _brute(
    algebra: str, name: str, observed: tuple[str | None, ...], bounds: tuple[int, ...]
) -> list[Path]:
    """The paths at the observations, with each unobserved tape summed over."""
    choices = [
        [tuple("ab".index(ch) for ch in text)] if text is not None else _words(bound)
        for text, bound in zip(observed, bounds, strict=True)
    ]
    enumeration = _enumeration(algebra)
    return [
        path
        for words in product(*(list(choice) for choice in choices))
        for path in enumeration.paths(name, words)
    ]


def _handler(algebra: str, name: str, operation: str):
    module, _ = _module(algebra)
    handler = next(
        item for item in module.handlers if item.name == f"{name}.{operation}.handler"
    )
    return _Query(handler.foreign, name), handler.output_type, module


def _observation(module: QiecModule, query: _Query, tape: int, text: str | None):
    text_id, split_id, any_id = query.adapter.words[tape]
    constructor = next(item for item in module.constructors if item.id == any_id)
    family = next(item for item in module.families if item.id == constructor.family)
    result_type = TypeApplication(constructor=family.type_constructor)
    if text is None:
        return RuntimeConstructor(
            constructor=any_id, static_arguments=(), fields=(), result_type=result_type
        )
    return RuntimeConstructor(
        constructor=text_id,
        static_arguments=(),
        fields=(text,),
        result_type=result_type,
    )


def _weights(
    algebra: str, query: _Query, values: dict[str, torch.Tensor] | None = None
):
    tensors = []
    for label in query.adapter.fields:
        value = (
            values[label]
            if values is not None
            else torch.tensor(_VALUES[label], dtype=torch.float64)
        )
        tensors.append(value.log() if algebra == "logprob" else value)
    return RuntimeRecord(labels=query.adapter.fields, values=tuple(tensors))


def _limits(states: int, work: int, closure: int) -> RuntimeRecord:
    return RuntimeRecord(
        labels=("closure", "states", "work"),
        values=(torch.tensor(closure), torch.tensor(states), torch.tensor(work)),
    )


def _run(
    algebra: str,
    name: str,
    operation: str,
    observed: tuple[str | None, ...],
    *,
    limits: tuple[int, int, int] = _LIMITS,
    values: dict[str, torch.Tensor] | None = None,
    seed: float | None = None,
):
    query, result_type, module = _handler(algebra, name, operation)
    argument = (
        *(
            _observation(module, query, tape, text)
            for tape, text in enumerate(observed)
        ),
        _weights(algebra, query, values),
        _limits(*limits),
        *(() if seed is None else (torch.tensor(seed, dtype=torch.float64),)),
    )
    return query.evaluate(argument, result_type)


# relation, observations, and the length bound of each unobserved tape
_CASES = [
    ("edit", ("ab", "ab"), (0, 0)),
    ("edit", ("ab", None), (0, 7)),
    ("edit", (None, "b"), (9, 0)),
    ("edit", ("", None), (0, 6)),
    ("step", ("a", "b"), (0, 0)),
    ("step", ("b", None), (0, 1)),
    ("step", (None, "a"), (1, 0)),
    ("step", (None, None), (1, 1)),
    ("trimmed", (None, None), (1, 1)),
    ("back", ("a", None), (0, 1)),
    ("back", (None, None), (1, 1)),
    ("either", ("a", "a"), (0, 0)),
    ("either", (None, None), (1, 1)),
    ("twice", ("a", "ab"), (0, 0)),
    ("twice", ("b", None), (0, 7)),
    ("twice", (None, "a"), (1, 0)),
    ("chain", ("a", "b"), (0, 0)),
    ("chain", (None, "ab"), (1, 0)),
    ("then", ("ba", "a"), (0, 0)),
    ("then", (None, None), (2, 2)),
    ("outs", ("a",), (0,)),
    ("outs", (None,), (1,)),
    ("pairs", ("ab",), (0,)),
    ("pairs", (None,), (2,)),
    ("both", ("a",), (0,)),
    ("both", (None,), (2,)),
    ("visible", ("ab",), (0,)),
    ("fixed", ("ab",), (0,)),
    ("fixed", (None,), (7,)),
    ("star", ("ab", "a"), (0, 0)),
    ("star", ("", ""), (0, 0)),
    ("linked", ("a", "a", "ab"), (0, 0, 0)),
    ("linked", ("a", None, None), (0, 1, 7)),
    ("linked", (None, None, "a"), (1, 1, 0)),
]


def _case_id(case) -> str:
    name, observed, _ = case
    return f"{name}-" + "-".join(
        "any" if item is None else item or "eps" for item in observed
    )


def _outputs(name: str, observed: tuple[str | None, ...], algebra: str) -> int:
    module, compiler = _module(algebra)
    del module
    from quivers.qiec._text_relation import relation_layout

    spec = (
        compiler.relation_specs.get(name)
        or compiler.composed_relation_specs.get(name)
        or compiler.transformed_relation_specs.get(name)
    )
    return relation_layout(spec).input_tapes


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_queries_agree_with_enumerated_paths(algebra, case):
    name, observed, bounds = case
    paths = _brute(algebra, name, observed, bounds)
    weights = [exp(_log_weight(counts)) for counts, _ in paths]
    total = sum(weights)
    assert total > 0

    weight = float(_run(algebra, name, "weight", observed))
    expected = total if algebra == "markov" else log(total)
    assert weight == pytest.approx(expected, rel=_RELATIVE, abs=1e-12)

    counts = _run(algebra, name, "expected_counts", observed)
    for label, value in zip(counts.labels, counts.values, strict=True):
        mean = sum(
            dict(path_counts).get(label, 0) * w
            for (path_counts, _), w in zip(paths, weights, strict=True)
        )
        assert float(value) == pytest.approx(mean / total, rel=_RELATIVE, abs=1e-9)

    entropy = -sum(w / total * log(w / total) for w in weights)
    assert float(_run(algebra, name, "entropy", observed)) == pytest.approx(
        entropy, rel=_RELATIVE, abs=1e-9
    )

    best = _run(algebra, name, "best", observed)
    top = max(weights)
    best_weight = float(best.field("weight"))
    assert best_weight == pytest.approx(
        top if algebra == "markov" else log(top), rel=_RELATIVE
    )
    winners = [path for path, w in zip(paths, weights, strict=True) if w == top]
    if len(winners) == 1:
        (winner,) = winners
        counted = dict(winner[0])
        record = best.field("counts")
        for label, value in zip(record.labels, record.values, strict=True):
            assert float(value) == counted.get(label, 0)
        for tape, word in enumerate(winner[1]):
            text = best.field(f"tape{tape}").fields[0]
            assert tuple("ab".index(symbol) for symbol in text.split()) == word

    inputs = _outputs(name, observed, algebra)
    if inputs < len(observed) and None not in observed[:inputs]:
        marginal = (*observed[:inputs], *(None,) * (len(observed) - inputs))
        unobserved = _brute(
            algebra,
            name,
            marginal,
            tuple(
                bound if text is None or tape >= inputs else 0
                for tape, (text, bound) in enumerate(
                    zip(observed, _marginal_bounds(name, bounds), strict=True)
                )
            ),
        )
        mass = sum(exp(_log_weight(counts)) for counts, _ in unobserved)
        assert float(_run(algebra, name, "log_prob", observed)) == pytest.approx(
            log(total / mass), rel=_RELATIVE, abs=1e-9
        )


def _marginal_bounds(name: str, bounds: tuple[int, ...]) -> tuple[int, ...]:
    """Length bounds for every output tape once it is unobserved."""
    output_bound = {
        "edit": 7,
        "step": 1,
        "trimmed": 1,
        "back": 1,
        "either": 1,
        "twice": 7,
        "chain": 7,
        "then": 2,
        "outs": 1,
        "pairs": 2,
        "both": 2,
        "visible": 7,
        "fixed": 7,
        "star": 8,
        "linked": 7,
    }[name]
    return tuple(max(bound, output_bound) for bound in bounds)


_DRAWS = 3000
"""Paths drawn per law in the statistical check of `sample`."""


@pytest.mark.parametrize(
    ("algebra", "name", "observed", "bounds"),
    [
        ("markov", "edit", ("ab", None), (0, 7)),
        ("logprob", "twice", ("b", None), (0, 7)),
        ("markov", "star", ("ab", None), (0, 8)),
    ],
)
def test_sampled_words_follow_the_enumerated_law(algebra, name, observed, bounds):
    paths = _brute(algebra, name, observed, bounds)
    law: Counter[tuple[Word, ...]] = Counter()
    for counts, words in paths:
        law[words] += exp(_log_weight(counts))
    total = sum(law.values())
    seeds = torch.rand(_DRAWS, generator=torch.Generator().manual_seed(7))
    drawn: Counter[tuple[Word, ...]] = Counter()
    for seed in seeds.tolist():
        path = _run(algebra, name, "sample", observed, seed=seed)
        words = tuple(
            tuple(
                "ab".index(symbol)
                for symbol in path.field(f"tape{tape}").fields[0].split()
            )
            for tape in range(len(observed))
        )
        drawn[words] += 1
        counted = dict(zip(path.field("counts").labels, path.field("counts").values))
        uses = sum(
            float(value) * log(_VALUES[label]) for label, value in counted.items()
        )
        weight = float(path.field("weight"))
        assert (weight if algebra == "logprob" else log(weight)) == pytest.approx(uses)
    for words, mass in law.items():
        p = mass / total
        tolerance = 4.0 * (p * (1 - p) / _DRAWS) ** 0.5 + 1e-3
        assert abs(drawn[words] / _DRAWS - p) <= tolerance, words


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
def test_closure_zero_refuses_a_cycle_and_names_the_limit(algebra):
    with pytest.raises(ValueError, match="raise `closure`"):
        _run(algebra, "edit", "weight", ("ab", None), limits=(4096, 65536, 0))
    with pytest.raises(ValueError, match="raise `closure`"):
        _run(algebra, "star", "weight", ("a", "a"), limits=(4096, 65536, 0))
    weight = _run(algebra, "edit", "weight", ("ab", "ab"), limits=(4096, 65536, 0))
    assert torch.isfinite(weight)


def test_symbols_outside_the_alphabet_and_small_limits_are_named():
    with pytest.raises(ValueError, match=r"tape 0 of 'edit'.*'c' at position 1"):
        _run("markov", "edit", "weight", ("ac", "ab"))
    with pytest.raises(ValueError, match="raise `states`"):
        _run("markov", "edit", "weight", ("abab", "abab"), limits=(3, 65536, 0))
    with pytest.raises(ValueError, match="raise `work`"):
        _run("markov", "twice", "weight", ("a", "a"), limits=(4096, 3, 0))
    with pytest.raises(ValueError, match="'states' must be nonnegative"):
        _run("markov", "edit", "weight", ("a", "a"), limits=(-1, 10, 0))


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
@pytest.mark.parametrize(
    ("name", "observed"),
    [
        ("edit", ("ab", None)),
        ("chain", ("a", "ab")),
        ("twice", ("b", "a")),
    ],
)
def test_derivatives_of_queries_match_the_enumeration(algebra, name, observed):
    leaves = {
        label: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for label, value in _VALUES.items()
    }
    bounds = tuple(9 if text is None else 0 for text in observed)
    # paths with the same uses of every weight have the same weight
    multiplicity = Counter(
        counts for counts, _ in _brute(algebra, name, observed, bounds)
    )

    def weight_of(counts):
        return (
            torch.stack([count * leaves[label].log() for label, count in counts])
            .sum()
            .exp()
        )

    masses = [weight_of(counts) * times for counts, times in multiplicity.items()]
    paths = [(counts, ()) for counts in multiplicity]
    total = torch.stack(masses).sum()
    query, _, _ = _handler(algebra, name, "weight")
    used = [leaves[label] for label in query.adapter.fields]
    expected = {
        "weight": total if algebra == "markov" else total.log(),
        "expected_counts": sum(
            dict(counts).get("copy", 0) * mass
            for (counts, _), mass in zip(paths, masses, strict=True)
        )
        / total,
        "entropy": -sum(
            mass / total * (mass / times / total).log()
            for mass, times in zip(masses, multiplicity.values(), strict=True)
        ),
    }
    for operation, oracle in expected.items():
        value = _run(algebra, name, operation, observed, values=leaves)
        if operation == "expected_counts":
            value = value.field("copy")
        assert value.requires_grad
        actual = torch.autograd.grad(value, used, allow_unused=True)
        wanted = torch.autograd.grad(oracle, used, allow_unused=True, retain_graph=True)
        for a, b in zip(actual, wanted, strict=True):
            a = torch.zeros(()) if a is None else a
            b = torch.zeros(()) if b is None else b
            assert float(a) == pytest.approx(float(b), rel=1e-6, abs=1e-9)
