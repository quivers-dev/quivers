"""Generated relation queries against the path-enumeration oracle.

Every relation of the module below, primitive or derived, is queried
through its public generated members (`R.weight`, `R.log_prob`,
`R.expected_counts`, `R.best`, `R.sample`, `R.entropy`, `R.textK`) from
QVR entries, and each documented result is compared with the oracle of
`tests/oracles/relation_paths.py`, which enumerates accepting paths from the
authored declarations and shares no code with the evaluator. An unobserved
tape is summed over every word up to a length that bounds the omitted mass
below the pinned tolerance.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import cache
import math
from math import log

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import ExecutionFailure
from quivers.qiec.entries import invoke_entry
from quivers.qiec.module import QiecModule
from tests.oracles.relation_paths import (
    Oracle,
    Relation,
    Word,
    exact_total,
    from_authored,
    summarize,
)

_SOURCE = """
object Sigma : {a, b}
object Item : FinSet 1
object Strings : String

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

_BATCH = 100
"""Paths drawn by one run of a sampling program."""

_RELATIONS = (
    "edit",
    "step",
    "twice",
    "back",
    "either",
    "then",
    "outs",
    "pairs",
    "both",
    "visible",
    "fixed",
    "trimmed",
    "star",
    "linked",
    "chain",
)


def _fields(relation: Relation) -> tuple[str, ...]:
    if relation.operation == "primitive":
        names = {weight for *_, weight in relation.arcs}
        names |= {weight for _, weight in (*relation.initial, *relation.final)}
        return tuple(sorted(names))
    return tuple(sorted({name for item in relation.operands for name in _fields(item)}))


def _wrappers(name: str, relation: Relation, algebra: str) -> str:
    """QVR entries that call each generated member of one relation."""
    tapes = len(relation.alphabets)
    fields = _fields(relation)
    carrier = "Real" if algebra == "markov" else "LogWeight"
    convert = "{}" if algebra == "markov" else "weight({})"
    lines = []
    for tape in range(tapes):
        lines.append(
            f"define {name}__obs{tape}(text : String, seen : Bool) : "
            f"{name}.Tape{tape} !{{}} =\n"
            f"    if seen then\n        return {name}.tape{tape}(text)\n"
            f"    else\n        return {name}.any{tape}\n"
        )
    values = ", ".join(f"v_{field} : Real" for field in fields)
    record = ", ".join(f"{field} = {convert.format('v_' + field)}" for field in fields)
    lines.append(
        f"define {name}__weights({values}) : {name}.Weights !{{}} =\n"
        f"    return {{{record}}}\n"
    )
    parameters = ", ".join(
        [f"t{tape} : String, s{tape} : Bool" for tape in range(tapes)]
        + [f"v_{field} : Real" for field in fields]
        + ["states : Int, work : Int, closure : Int"]
    )
    prelude = "".join(
        f"    let o{tape} <- {name}__obs{tape}(t{tape}, s{tape})\n"
        for tape in range(tapes)
    ) + (
        f"    let w <- {name}__weights({', '.join('v_' + field for field in fields)})\n"
        "    let limits = {states = states, work = work, closure = closure}\n"
    )
    observations = ", ".join(f"o{tape}" for tape in range(tapes))
    call = f"({observations}, w, limits)"
    counts = ", ".join(f"c.{field}" for field in fields)
    texts = "".join(
        f"    let x{tape} <- {name}.text{tape}(p.tape{tape})\n" for tape in range(tapes)
    )
    words = ", ".join(f"x{tape}" for tape in range(tapes))
    width = len(fields)
    result = " * ".join([carrier, f"Real[Fin {width}]", *(["String"] * tapes)])
    lines.append(
        f"export define {name}__weight({parameters}) : {carrier} !{{}} =\n"
        + prelude
        + f"    {name}.weight{call}\n"
    )
    if relation.inputs < tapes:
        lines.append(
            f"export define {name}__log_prob({parameters}) : LogWeight !{{}} =\n"
            + prelude
            + f"    {name}.log_prob{call}\n"
        )
    lines.append(
        f"export define {name}__entropy({parameters}) : Real !{{}} =\n"
        + prelude
        + f"    {name}.entropy{call}\n"
    )
    lines.append(
        f"export define {name}__counts({parameters}) : Real[Fin {width}] !{{}} =\n"
        + prelude
        + f"    let c <- {name}.expected_counts{call}\n"
        + f"    return [{counts}]\n"
    )
    if relation.operation == "primitive":
        lines.append(
            f"export define {name}__arc_counts({parameters}) : "
            f"Real[Fin {len(relation.arcs)}] !{{}} =\n"
            + prelude
            + f"    {name}.expected_arc_counts{call}\n"
        )
    lines.append(
        f"export define {name}__best({parameters}) : {result} !{{}} =\n"
        + prelude
        + f"    let p <- {name}.best{call}\n"
        + "    let c = p.counts\n"
        + texts
        + f"    return (p.weight, [{counts}], {words})\n"
    )
    lines.append(
        f"define {name}__draw({parameters}) : String !{{random}} =\n"
        + prelude
        + f"    let p <- {name}.sample{call}\n"
        + f"    {name}.text{tapes - 1}(p.tape{tapes - 1})\n"
        + f"\nexport program {name}__sample({parameters}) : Item -> Strings\n"
        + f"    let words <- traverse({list(range(_BATCH))}, i -> {name}__draw("
        + ", ".join(
            [f"t{tape}, s{tape}" for tape in range(tapes)]
            + [f"v_{field}" for field in fields]
            + ["states, work, closure"]
        )
        + "))\n    return words\n"
    )
    return "\n".join(lines)


@cache
def _module(algebra: str) -> tuple[QiecModule, dict[str, Relation]]:
    source = _SOURCE.replace("ALGEBRA", algebra)
    authored = Compiler(parse(source), module_name="authored")
    specs = {
        **authored.relation_specs,
        **authored.composed_relation_specs,
        **authored.transformed_relation_specs,
    }
    relations = {name: from_authored(specs[name]) for name in _RELATIONS}
    source += "\n" + "\n".join(
        _wrappers(name, relations[name], algebra) for name in _RELATIONS
    )
    compiler = Compiler(parse(source), module_name=f"queries_{algebra}")
    module = compiler.qiec_module
    assert module is not None
    return module, relations


def _arguments(
    algebra: str,
    name: str,
    observed: tuple[str | None, ...],
    limits: tuple[int, int, int] = _LIMITS,
    values: dict[str, torch.Tensor] | None = None,
) -> tuple:
    _, relations = _module(algebra)
    words: list[object] = []
    for text in observed:
        words.extend((text or "", text is not None))
    weights = []
    for field in _fields(relations[name]):
        value = (
            values[field]
            if values is not None
            else torch.tensor(_VALUES[field], dtype=torch.float64)
        )
        weights.append(value.log() if algebra == "logprob" else value)
    return (*words, *weights, *limits)


def _run(algebra: str, name: str, member: str, observed, **options):
    module, _ = _module(algebra)
    return invoke_entry(
        module, f"{name}__{member}", _arguments(algebra, name, observed, **options)
    ).value


def _best(
    algebra: str, name: str, observed, **options
) -> tuple[torch.Tensor, torch.Tensor, tuple[str, ...]]:
    """The weight, counts, and texts of the `best` path."""
    value = _run(algebra, name, "best", observed, **options)
    assert isinstance(value, tuple)
    weight, counts, *texts = value
    assert isinstance(weight, torch.Tensor) and isinstance(counts, torch.Tensor)
    assert all(isinstance(text, str) for text in texts)
    return weight, counts, tuple(texts)


def _word(text: str) -> Word:
    return tuple("ab".index(symbol) for symbol in text)


def _oracle_paths(algebra, name, observed, bounds):
    _, relations = _module(algebra)
    oracle = Oracle(hidden=2, depth=13)
    return oracle.observe(
        relations[name],
        [None if text is None else _word(text) for text in observed],
        bounds,
    )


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

_OUTPUT_BOUND = {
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
}
"""The length bound of every output tape once `log_prob` leaves it unobserved."""


def _case_id(case) -> str:
    name, observed, _ = case
    return f"{name}-" + "-".join(
        "any" if item is None else item or "eps" for item in observed
    )


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_queries_agree_with_enumerated_paths(algebra, case):
    name, observed, bounds = case
    _, relations = _module(algebra)
    relation = relations[name]
    fields = _fields(relation)
    paths = _oracle_paths(algebra, name, observed, bounds)
    summary = summarize(paths, _VALUES)
    assert summary.total > 0

    weight = float(_run(algebra, name, "weight", observed))
    expected = summary.total if algebra == "markov" else log(summary.total)
    assert weight == pytest.approx(expected, rel=_RELATIVE, abs=1e-12)

    counts = _run(algebra, name, "counts", observed)
    for field, value in zip(fields, counts.tolist(), strict=True):
        assert value == pytest.approx(
            summary.counts.get(field, 0.0), rel=_RELATIVE, abs=1e-9
        )

    if relation.operation == "primitive":
        arcs = _run(algebra, name, "arc_counts", observed).tolist()
        assert len(arcs) == len(relation.arcs)
        for arc, value in enumerate(arcs):
            assert value == pytest.approx(
                summary.arcs.get(arc, 0.0), rel=_RELATIVE, abs=1e-9
            )

    assert float(_run(algebra, name, "entropy", observed)) == pytest.approx(
        summary.entropy, rel=_RELATIVE, abs=1e-9
    )

    best_weight, best_counts, texts = _best(algebra, name, observed)
    assert float(best_weight) == pytest.approx(
        summary.best if algebra == "markov" else log(summary.best), rel=_RELATIVE
    )
    weights = [summarize([path], _VALUES).total for path in paths]
    winners = [
        path for path, w in zip(paths, weights, strict=True) if w == summary.best
    ]
    if len(winners) == 1:
        (winner,) = winners
        used = dict(winner.uses)
        assert best_counts.tolist() == [float(used.get(field, 0)) for field in fields]
        assert tuple(_word(text) for text in texts) == winner.words

    inputs = relation.inputs
    if inputs < len(observed) and None not in observed[:inputs]:
        marginal = (*observed[:inputs], *(None,) * (len(observed) - inputs))
        unobserved = _oracle_paths(
            algebra,
            name,
            marginal,
            tuple(
                bound if tape < inputs else max(bound, _OUTPUT_BOUND[name])
                for tape, bound in enumerate(bounds)
            ),
        )
        mass = summarize(unobserved, _VALUES).total
        assert float(_run(algebra, name, "log_prob", observed)) == pytest.approx(
            log(summary.total / mass), rel=_RELATIVE, abs=1e-9
        )


def _documented_order(algebra: str, fields: tuple[str, ...], path) -> tuple:
    """The documented order of `best`, written from the reference page alone.

    A path ranks first by larger exact weight, fewer uses in all, earlier
    words tape by tape (shorter first, then in symbol order), and fewer
    uses weight by weight in name order.
    """
    uses = dict(path.uses)
    if algebra == "markov":
        weight = Fraction(1)
        for field, count in uses.items():
            weight *= Fraction(_VALUES[field]) ** count
    else:
        weight = sum(
            (count * Fraction(log(_VALUES[field])) for field, count in uses.items()),
            Fraction(0),
        )
    return (
        -weight,
        sum(uses.values()),
        tuple((len(word), word) for word in path.words),
        tuple(uses.get(field, 0) for field in fields),
    )


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_best_is_the_first_path_in_the_documented_order(algebra, case):
    name, observed, bounds = case
    _, relations = _module(algebra)
    fields = _fields(relations[name])
    paths = _oracle_paths(algebra, name, observed, bounds)
    first = min(paths, key=lambda path: _documented_order(algebra, fields, path))
    # every path the truncated enumeration leaves out weighs at most the
    # mass it leaves out, the full path sum less the enumerated one, so
    # the enumerated first path is the true first one when it weighs more
    weight = summarize([first], _VALUES).total
    full = float(_run(algebra, name, "weight", observed))
    full = full if algebra == "markov" else math.exp(full)
    omitted = max(full - summarize(paths, _VALUES).total, 0.0)
    assert weight > omitted + 1e-9 * full
    best_weight, best_counts, texts = _best(algebra, name, observed)
    used = dict(first.uses)
    assert best_counts.tolist() == [float(used.get(field, 0)) for field in fields]
    assert tuple(_word(text) for text in texts) == first.words
    assert float(best_weight) == pytest.approx(
        weight if algebra == "markov" else log(weight), rel=_RELATIVE
    )


_DRAWS = 1500
"""Paths drawn per law in the statistical check of `sample`."""


def _parameter_names(algebra: str, name: str) -> tuple[str, ...]:
    _, relations = _module(algebra)
    relation = relations[name]
    return (
        *(
            item
            for tape in range(len(relation.alphabets))
            for item in (f"t{tape}", f"s{tape}")
        ),
        *(f"v_{field}" for field in _fields(relation)),
        "states",
        "work",
        "closure",
    )


@pytest.mark.parametrize(
    ("algebra", "name", "observed", "bounds"),
    [
        ("markov", "edit", ("ab", None), (0, 7)),
        ("logprob", "twice", ("b", None), (0, 7)),
        ("markov", "star", ("ab", None), (0, 8)),
    ],
)
def test_sampled_words_follow_the_enumerated_law(algebra, name, observed, bounds):
    paths = _oracle_paths(algebra, name, observed, bounds)
    law: Counter[Word] = Counter()
    for words, probability in summarize(paths, _VALUES).law.items():
        law[words[-1]] += probability
    module, _ = _module(algebra)
    data = dict(
        zip(
            _parameter_names(algebra, name),
            _arguments(algebra, name, observed),
            strict=True,
        )
    )
    drawn: Counter[Word] = Counter(
        _word(text)
        for seed in range(_DRAWS // _BATCH)
        for text in invoke_entry(module, f"{name}__sample", data=data, seed=seed).value
    )
    for word, p in law.items():
        tolerance = 4.0 * (p * (1 - p) / _DRAWS) ** 0.5 + 1e-3
        assert abs(drawn[word] / _DRAWS - p) <= tolerance, word


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
def test_closure_zero_refuses_a_cycle_and_names_the_limit(algebra):
    with pytest.raises(ExecutionFailure, match="raise `closure`"):
        _run(algebra, "edit", "weight", ("ab", None), limits=(4096, 65536, 0))
    with pytest.raises(ExecutionFailure, match="raise `closure`"):
        _run(algebra, "star", "weight", ("a", "a"), limits=(4096, 65536, 0))
    weight = _run(algebra, "edit", "weight", ("ab", "ab"), limits=(4096, 65536, 0))
    assert torch.isfinite(weight)


def test_symbols_outside_the_alphabet_and_small_limits_are_named():
    with pytest.raises(ExecutionFailure, match=r"tape 0 of 'edit'.*'c' at position 1"):
        _run("markov", "edit", "weight", ("ac", "ab"))
    with pytest.raises(ExecutionFailure, match="raise `states`"):
        _run("markov", "edit", "weight", ("abab", "abab"), limits=(3, 65536, 0))
    with pytest.raises(ExecutionFailure, match="raise `work`"):
        _run("markov", "twice", "weight", ("a", "a"), limits=(4096, 3, 0))
    with pytest.raises(ExecutionFailure, match="'states' must be nonnegative"):
        _run("markov", "edit", "weight", ("a", "a"), limits=(-1, 10, 0))


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
@pytest.mark.parametrize(
    ("name", "observed"),
    [("edit", ("ab", None)), ("chain", ("a", "ab")), ("twice", ("b", "a"))],
)
def test_derivatives_of_queries_match_the_enumeration(algebra, name, observed):
    leaves = {
        label: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for label, value in _VALUES.items()
    }
    bounds = tuple(9 if text is None else 0 for text in observed)
    # paths with the same uses of every weight have the same weight
    multiplicity = Counter(
        path.uses for path in _oracle_paths(algebra, name, observed, bounds)
    )

    def weight_of(uses):
        return (
            torch.stack([count * leaves[label].log() for label, count in uses])
            .sum()
            .exp()
        )

    masses = [weight_of(uses) * times for uses, times in multiplicity.items()]
    total = torch.stack(masses).sum()
    _, relations = _module(algebra)
    fields = _fields(relations[name])
    used = [leaves[field] for field in fields]
    tracked = fields.index("copy") if "copy" in fields else fields.index("keep")
    expected = {
        "weight": total if algebra == "markov" else total.log(),
        "counts": sum(
            dict(uses).get(fields[tracked], 0) * mass
            for uses, mass in zip(multiplicity, masses, strict=True)
        )
        / total,
        "entropy": -sum(
            mass / total * (mass / times / total).log()
            for mass, times in zip(masses, multiplicity.values(), strict=True)
        ),
    }
    for member, oracle in expected.items():
        value = _run(algebra, name, member, observed, values=leaves)
        if member == "counts":
            value = value[tracked]
        assert value.requires_grad
        actual = torch.autograd.grad(value, used, allow_unused=True)
        wanted = torch.autograd.grad(oracle, used, allow_unused=True, retain_graph=True)
        for a, b in zip(actual, wanted, strict=True):
            a = torch.zeros(()) if a is None else a
            b = torch.zeros(()) if b is None else b
            assert float(a) == pytest.approx(float(b), rel=1e-6, abs=1e-9)


def test_an_insertion_loop_matches_the_geometric_series_exactly():
    # with the input empty and the output unobserved, every path inserts k
    # symbols, so the path sum is one * stop / (1 - 2 * ins)
    _, relations = _module("markov")
    values = {
        name: Fraction(value).limit_denominator(10**6)
        for name, value in _VALUES.items()
    }
    closed = values["one"] * values["stop"] / (1 - 2 * values["ins"])
    paths = Oracle().observe(relations["edit"], [(), None], [0, 8])
    truncated = exact_total(paths, values)
    assert 0 < closed - truncated < Fraction(1, 10**15)
    assert float(_run("markov", "edit", "weight", ("", None))) == pytest.approx(
        float(closed), rel=1e-12
    )
