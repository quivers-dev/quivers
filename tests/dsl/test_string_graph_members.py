"""The generated members of a string graph, checked against enumeration.

The graph is a message with a prior and two transcriptions, each a copy
channel that keeps length, so every word of every variable has the length
of the observed first transcription and the posterior is a finite sum over
the messages and second transcriptions of that length. Every member is
compared with that sum: the weight, each variable's conditional log
probability, the expected counts, the path entropy, the best path, and the
law of a sampled path, in both algebras, with scalar and indexed weights.
"""

from __future__ import annotations

from collections import Counter
from functools import cache
from itertools import product
from math import exp, log

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import qiec_binding_map
from quivers.qiec import ExecutionFailure, QiecModule, dumps
from quivers.qiec import loads as wire_loads
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord
from quivers.transpile.qiec_ir import outcome_capability_diagnostics

_SIGMA = ("a", "b")
_PRIOR = {"one": 1.0, "pa": 0.3, "pb": 0.2, "stop": 0.5}
_SAME = (0.8, 0.7)
_DIFF = 0.1
_LIMITS = "{states = 4096, work = 1000000, closure = 64}"


def _relations(algebra: str, indexed: bool) -> str:
    """The prior and the copy channel, scalar or indexed in the copy weight."""
    if indexed:
        copy = (
            "relation copy [algebra=ALGEBRA]\n"
            "    input Sigma\n"
            "    output Sigma\n"
            "    state q\n"
            "    initial q [weight=one]\n"
            "    for x in Sigma\n"
            "        arc q -> q [labels=(x, x), weight=same[x]]\n"
            "    for x in Sigma, y in Sigma when x != y\n"
            "        arc q -> q [labels=(x, y), weight=diff]\n"
            "    final q [weight=one]\n"
        )
    else:
        copy = (
            "relation copy [algebra=ALGEBRA, states=1]\n"
            "    input Sigma\n"
            "    output Sigma\n"
            "    initial 0 [weight=one]\n"
            "    arc 0 -> 0 [labels=(0, 0), weight=same_a]\n"
            "    arc 0 -> 0 [labels=(1, 1), weight=same_b]\n"
            "    arc 0 -> 0 [labels=(0, 1), weight=diff]\n"
            "    arc 0 -> 0 [labels=(1, 0), weight=diff]\n"
            "    final 0 [weight=one]\n"
        )
    prior = (
        "relation prior [algebra=ALGEBRA, states=1]\n"
        "    input Sigma\n"
        "    initial 0 [weight=one]\n"
        "    arc 0 -> 0 [labels=(0), weight=pa]\n"
        "    arc 0 -> 0 [labels=(1), weight=pb]\n"
        "    final 0 [weight=stop]\n"
    )
    return (prior + "\n" + copy).replace("ALGEBRA", algebra)


_GRAPH = """
string_graph recording
    variable message : Sigma
    variable first : Sigma
    variable second : Sigma
    factor prior(message)
    factor copy(message, first)
    factor copy(message, second)
"""


def _source(algebra: str, indexed: bool) -> str:
    """A module with the graph and one entry per member."""
    carrier = "Real" if algebra == "markov" else "LogWeight"
    scalar = (
        f"one : {carrier}, pa : {carrier}, pb : {carrier}, stop : {carrier}, "
        f"diff : {carrier}"
    )
    if indexed:
        parameters = f"{scalar}, same : {carrier}[Sigma]"
        record = "one = one, pa = pa, pb = pb, stop = stop, diff = diff, same = same"
    else:
        parameters = f"{scalar}, same_a : {carrier}, same_b : {carrier}"
        record = (
            "one = one, pa = pa, pb = pb, stop = stop, diff = diff, "
            "same_a = same_a, same_b = same_b"
        )
    observed = (
        "{first = recording.first.word(f)}",
        "{first = recording.first.word(f), second = recording.second.word(s)}",
        "{message = recording.message.word(m), first = recording.first.word(f)}",
        "{first = recording.first.word(f), second = recording.second.word(s), "
        "message = recording.message.word(m)}",
    )
    lines = [
        "object Sigma : {a, b}",
        "",
        _relations(algebra, indexed),
        _GRAPH,
    ]
    signature = f"(m : String, f : String, s : String, {parameters})"
    for name, result, call, observations in (
        ("weight_first", carrier, "recording.weight", observed[0]),
        ("weight_both", carrier, "recording.weight", observed[1]),
        ("weight_message", carrier, "recording.weight", observed[2]),
        ("weight_all", carrier, "recording.weight", observed[3]),
        ("message_given_first", "LogWeight", "recording.message.log_prob", observed[2]),
        ("second_given_all", "LogWeight", "recording.second.log_prob", observed[3]),
        ("counts_first", "recording.Counts", "recording.expected_counts", observed[0]),
        ("entropy_first", "Real", "recording.entropy", observed[0]),
        ("best_first", "recording.Path", "recording.best", observed[0]),
    ):
        lines.append(
            f"export define {name}{signature} : {result} !{{}} =\n"
            f"    {call}({observations}, {{{record}}}, {_LIMITS})\n"
        )
    lines.append(
        f"export define draw{signature} : recording.Words !{{random}} =\n"
        f"    let p <- recording.sample({observed[0]}, {{{record}}}, {_LIMITS})\n"
        "    return p.words\n"
    )
    lines.append(
        "export define spell(m : String) : String !{} =\n"
        "    recording.message.text(recording.message.split(m))\n"
    )
    return "\n".join(lines)


@cache
def _module(algebra: str, indexed: bool) -> QiecModule:
    module = loads(_source(algebra, indexed)).qiec
    assert module is not None
    return module


def _arguments(
    algebra: str, indexed: bool, m: str, f: str, s: str
) -> tuple[HostValue, ...]:
    """The entry arguments: the words and the weights, in the algebra."""

    def scalar(value: float) -> torch.Tensor:
        number = value if algebra == "markov" else log(value)
        return torch.tensor(number, dtype=torch.float64)

    weights: list[HostValue] = [
        scalar(_PRIOR[key]) for key in ("one", "pa", "pb", "stop")
    ]
    weights.append(scalar(_DIFF))
    if indexed:
        same = torch.tensor(
            _SAME if algebra == "markov" else tuple(log(v) for v in _SAME),
            dtype=torch.float64,
        )
        # a tensor over Sigma is bound by its symbols
        weights.append(
            {
                "dims": ("Sigma",),
                "coords": {"Sigma": ("Sigma.a", "Sigma.b")},
                "data": same,
            }
        )
    else:
        weights.extend(scalar(value) for value in _SAME)
    return (m, f, s, *weights)


def _copy(source: str, target: str) -> float:
    if len(source) != len(target):
        return 0.0
    value = 1.0
    for x, y in zip(source, target, strict=True):
        value *= _SAME[_SIGMA.index(x)] if x == y else _DIFF
    return value


def _prior(word: str) -> float:
    value = _PRIOR["one"] * _PRIOR["stop"]
    for symbol in word:
        value *= _PRIOR["pa"] if symbol == "a" else _PRIOR["pb"]
    return value


def _joint(first: str) -> dict[tuple[str, str], float]:
    """Every (message, second) pair of positive weight given the first."""
    words = ["".join(item) for item in product(_SIGMA, repeat=len(first))]
    return {
        (m, s): _prior(m) * _copy(m, first) * _copy(m, s) for m in words for s in words
    }


def _uses(m: str, first: str, second: str) -> dict[str, float]:
    """The weights one path of the graph uses, by field of the scalar layout."""
    uses: Counter[str] = Counter()
    uses["one"] += 5
    uses["stop"] += 1
    for symbol in m:
        uses["pa" if symbol == "a" else "pb"] += 1
    for target in (first, second):
        for x, y in zip(m, target, strict=True):
            uses[("same_" + x) if x == y else "diff"] += 1
    return dict(uses)


def _value(algebra: str, tensor: HeldValue) -> float:
    """A weight as a probability."""
    assert isinstance(tensor, torch.Tensor)
    number = float(tensor)
    return number if algebra == "markov" else exp(number)


_CASES = [
    ("markov", False),
    ("logprob", False),
    ("markov", True),
    ("logprob", True),
]


@pytest.mark.parametrize(("algebra", "indexed"), _CASES)
@pytest.mark.parametrize("first", ["ab", "b", ""])
def test_weights_and_conditionals_match_enumeration(algebra, indexed, first):
    module = _module(algebra, indexed)
    joint = _joint(first)
    total = sum(joint.values())

    def run(entry: str, m: str = "", s: str = "") -> HeldValue:
        arguments = _arguments(algebra, indexed, m, first, s)
        return invoke_entry(module, entry, arguments).value

    assert _value(algebra, run("weight_first")) == pytest.approx(total, rel=1e-12)
    for (m, s), weight in joint.items():
        assert _value(algebra, run("weight_all", m, s)) == pytest.approx(
            weight, rel=1e-12
        )
        marginal = sum(value for (other, _), value in joint.items() if other == m)
        assert _value(algebra, run("weight_message", m)) == pytest.approx(
            marginal, rel=1e-12
        )
        given = run("message_given_first", m)
        assert isinstance(given, torch.Tensor)
        assert float(given) == pytest.approx(log(marginal / total), rel=1e-12)
        second = run("second_given_all", m, s)
        assert isinstance(second, torch.Tensor)
        assert float(second) == pytest.approx(log(weight / marginal), rel=1e-12)
    both = {
        s: sum(value for (_, other), value in joint.items() if other == s)
        for _, s in joint
    }
    for s, weight in both.items():
        assert _value(algebra, run("weight_both", "", s)) == pytest.approx(
            weight, rel=1e-12
        )


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
@pytest.mark.parametrize("first", ["ab", "ba"])
def test_counts_entropy_and_best_match_enumeration(algebra, first):
    module = _module(algebra, False)
    joint = _joint(first)
    total = sum(joint.values())
    arguments = _arguments(algebra, False, "", first, "")
    counts = invoke_entry(module, "counts_first", arguments).value
    assert isinstance(counts, RuntimeRecord)
    expected: dict[str, float] = dict.fromkeys(counts.labels, 0.0)
    for (m, s), weight in joint.items():
        for field, uses in _uses(m, first, s).items():
            expected[field] += weight / total * uses
    for label in counts.labels:
        count = counts.field(label)
        assert isinstance(count, torch.Tensor)
        assert float(count) == pytest.approx(expected[label], rel=1e-10, abs=1e-12)
    entropy = invoke_entry(module, "entropy_first", arguments).value
    assert isinstance(entropy, torch.Tensor)
    assert float(entropy) == pytest.approx(
        -sum(w / total * log(w / total) for w in joint.values() if w > 0), rel=1e-10
    )
    best = invoke_entry(module, "best_first", arguments).value
    assert isinstance(best, RuntimeRecord)
    (m, s), weight = max(joint.items(), key=lambda item: item[1])
    words = best.field("words")
    assert isinstance(words, RuntimeRecord)
    assert {label: _text(words.field(label)) for label in words.labels} == {
        "first": first,
        "message": m,
        "second": s,
    }
    assert _value(algebra, best.field("weight")) == pytest.approx(weight, rel=1e-12)


def _text(word: HeldValue) -> str:
    assert isinstance(word, RuntimeConstructor)
    (text,) = word.fields
    assert isinstance(text, str)
    return text.replace(" ", "")


def test_samples_follow_the_posterior():
    module = _module("markov", False)
    first = "ab"
    joint = _joint(first)
    total = sum(joint.values())
    draws = Counter()
    count = 400
    for seed in range(count):
        words = invoke_entry(
            module, "draw", _arguments("markov", False, "", first, ""), seed=seed
        ).value
        assert isinstance(words, RuntimeRecord)
        assert _text(words.field("first")) == first
        draws[(_text(words.field("message")), _text(words.field("second")))] += 1
    assert set(draws) <= {pair for pair, weight in joint.items() if weight > 0}
    # each pair's frequency is within five binomial deviations of its mass
    for pair, weight in joint.items():
        p = weight / total
        assert abs(draws[pair] / count - p) <= 5 * (p * (1 - p) / count) ** 0.5 + 1e-9


def test_an_omitted_variable_is_unobserved():
    source = _source("markov", False) + (
        "\nexport define spelled_out(f : String, one : Real, pa : Real, pb : Real, "
        "stop : Real, diff : Real, same_a : Real, same_b : Real) : Real !{} =\n"
        "    recording.weight({first = recording.first.word(f), second = "
        "recording.second.any, message = recording.message.any}, {one = one, pa = pa, "
        "pb = pb, stop = stop, diff = diff, same_a = same_a, same_b = same_b}, "
        f"{_LIMITS})\n"
    )
    module = loads(source).qiec
    assert module is not None
    weights = _arguments("markov", False, "", "ab", "")[3:]
    omitted = invoke_entry(module, "weight_first", ("", "ab", "", *weights)).value
    written = invoke_entry(module, "spelled_out", ("ab", *weights)).value
    assert isinstance(omitted, torch.Tensor) and isinstance(written, torch.Tensor)
    assert float(omitted) == float(written)


def test_rendering_and_refused_symbols():
    module = _module("markov", False)
    assert invoke_entry(module, "spell", ("a b a",)).value == "aba"
    with pytest.raises(ExecutionFailure, match="outside 'Sigma'"):
        invoke_entry(module, "spell", ("a c",))


_COMPONENTS = """object Sigma : {a, b}

relation prior [algebra=markov, states=1]
    input Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0), weight=pa]
    arc 0 -> 0 [labels=(1), weight=pb]
    final 0 [weight=stop]

string_graph pair
    variable left : Sigma
    variable right : Sigma
    variable fixed : Sigma [observed=(b, "a")]
    variable lone : Sigma
    factor prior(left)
    factor prior(right)

export define both(l : String, r : String) : Real !{} =
    pair.weight({left = pair.left.word(l), right = pair.right.word(r), lone = pair.lone.word("ab")}, {one = 1.0, pa = 0.3, pb = 0.2, stop = 0.5}, {states = 64, work = 4096, closure = 8})

export define free(l : String) : Real !{} =
    pair.weight({left = pair.left.word(l)}, {one = 1.0, pa = 0.3, pb = 0.2, stop = 0.5}, {states = 64, work = 4096, closure = 8})

export define fixed_word(l : String) : String !{} =
    let p <- pair.best({left = pair.left.word(l), right = pair.right.word(l), lone = pair.lone.word("a")}, {one = 1.0, pa = 0.3, pb = 0.2, stop = 0.5}, {states = 64, work = 4096, closure = 8})
    pair.fixed.text(p.words.fixed)
"""


def test_components_multiply_and_a_variable_in_no_factor_needs_a_word():
    module = loads(_COMPONENTS).qiec
    assert module is not None

    def prior(word: str) -> float:
        return _prior(word)

    value = invoke_entry(module, "both", ("ab", "b")).value
    assert isinstance(value, torch.Tensor)
    assert float(value) == pytest.approx(prior("ab") * prior("b"), rel=1e-12)
    assert invoke_entry(module, "fixed_word", ("a",)).value == "ba"
    with pytest.raises(ExecutionFailure, match="'lone' of 'pair' is in no factor"):
        invoke_entry(module, "free", ("ab",))


def test_a_fixed_word_names_symbols_of_its_alphabet():
    source = _COMPONENTS.replace('[observed=(b, "a")]', "[observed=(c)]")
    with pytest.raises(QiecDiagnosticError, match="'c', which is not a symbol"):
        loads(source)


_CYCLE = """object Sigma : {a, b}

relation copy [algebra=markov, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=same]
    arc 0 -> 0 [labels=(1, 1), weight=same]
    final 0 [weight=one]

string_graph loop
    variable x : Sigma
    variable y : Sigma
    variable z : Sigma
    factor copy(x, y)
    factor copy(y, z)
    factor copy(z, x)
"""


def test_a_cycle_refuses_the_queries_and_keeps_the_declaration():
    assert loads(_CYCLE).qiec is not None
    call = (
        "\nexport define total() : Real !{} =\n"
        '    loop.weight({x = loop.x.word("a")}, {one = 1.0, same = 1.0}, '
        "{states = 64, work = 4096, closure = 8})\n"
    )
    with pytest.raises(QiecDiagnosticError, match="has a cycle"):
        loads(_CYCLE + call)


def test_tooling_lists_every_member():
    bindings = qiec_binding_map(parse(_source("markov", False)))
    for member in (
        "weight",
        "expected_counts",
        "best",
        "sample",
        "entropy",
        *(
            f"{variable}.{name}"
            for variable in ("message", "first", "second")
            for name in ("Word", "word", "split", "any", "text", "log_prob")
        ),
    ):
        assert f"recording.{member}" in bindings


@pytest.mark.parametrize("target", ["stan", "pyro", "numpyro", "pymc", "turing"])
def test_every_query_entry_is_refused_by_a_target_with_its_capability(target):
    module = _module("markov", False)
    refused = {
        item.computation
        for item in outcome_capability_diagnostics(module, target)
        if item.feature == "string-graph-query"
    }
    assert {"weight_first", "message_given_first", "counts_first", "spell"} <= refused


def test_the_module_round_trips_through_the_wire_format():
    module = _module("logprob", True)
    decoded = wire_loads(dumps(module))
    assert isinstance(decoded, QiecModule)
    arguments = _arguments("logprob", True, "ab", "ab", "aa")
    decoded_weight = invoke_entry(decoded, "weight_all", arguments).value
    weight = invoke_entry(module, "weight_all", arguments).value
    assert isinstance(decoded_weight, torch.Tensor) and isinstance(weight, torch.Tensor)
    assert float(decoded_weight) == float(weight)
