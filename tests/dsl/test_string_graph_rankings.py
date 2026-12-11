"""Ranked words and pruned beliefs of string graph variables.

`G.v.best` ranks the words of a variable by their conditional probability
given the other observations, and is compared with enumeration over the
finite posterior of a graph whose channels keep length. `G.v.beliefs` runs
the pruned message schedule on candidate words; on a forest with a beam
that keeps every candidate it is the exact conditional within the
candidates, and on a graph with a cycle it is compared with the Python
runtime of the same schedule on the same graph, candidates, and settings.
"""

from __future__ import annotations

from functools import cache
from itertools import product
from math import exp, log

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl._relation_specs import authored_relation_specs
from quivers.dsl._string_graph_specs import authored_string_graph_specs
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import ExecutionFailure, QiecModule, dumps
from quivers.qiec import loads as wire_loads
from quivers.qiec._string_graph_queries import _GraphQuery
from quivers.qiec.contracts import ParameterId
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord
from quivers.qiec.foreign import StringGraphQuery
from quivers.qiec.relations import RationalRelationSpec
from quivers.core.relations import RelationLimitError
from quivers.core.relations.beliefs import PrunedStringBeliefResult
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers.core.relations.switches import engine_options
from quivers.qiec.string_solvers import PrunedStringBPConfig
from quivers.transpile.qiec_ir import outcome_capability_diagnostics

_SIGMA = ("a", "b")
_PRIOR = {"one": 1.0, "pa": 0.3, "pb": 0.2, "stop": 0.5}

_DECLARATIONS = """import std.data as D

object Sigma : {a, b}

relation prior [algebra=markov, states=1]
    input Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0), weight=pa]
    arc 0 -> 0 [labels=(1), weight=pb]
    final 0 [weight=stop]

relation copy [algebra=markov, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=same]
    arc 0 -> 0 [labels=(1, 1), weight=same]
    arc 0 -> 0 [labels=(0, 1), weight=diff]
    arc 0 -> 0 [labels=(1, 0), weight=diff]
    final 0 [weight=one]

relation drop [algebra=markov, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=same]
    arc 0 -> 0 [labels=(1, 1), weight=same]
    arc 0 -> 0 [labels=(0, eps), weight=diff]
    arc 0 -> 0 [labels=(1, eps), weight=diff]
    final 0 [weight=one]

relation lprior [algebra=logprob, states=1]
    input Sigma
    initial 0 [weight=lone]
    arc 0 -> 0 [labels=(0), weight=lpa]
    arc 0 -> 0 [labels=(1), weight=lpb]
    final 0 [weight=lstop]

relation lcopy [algebra=logprob, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=lone]
    arc 0 -> 0 [labels=(0, 0), weight=lsame]
    arc 0 -> 0 [labels=(1, 1), weight=lsame]
    arc 0 -> 0 [labels=(0, 1), weight=ldiff]
    arc 0 -> 0 [labels=(1, 0), weight=ldiff]
    final 0 [weight=lone]

string_graph recording
    variable message : Sigma
    variable first : Sigma
    variable second : Sigma
    factor prior(message)
    factor copy(message, first)
    factor copy(message, second)

string_graph logged
    variable message : Sigma
    variable first : Sigma
    factor lprior(message)
    factor lcopy(message, first)

string_graph dropped
    variable message : Sigma
    variable heard : Sigma
    factor prior(message)
    factor drop(message, heard)

string_graph loop
    variable x : Sigma
    variable y : Sigma
    variable z : Sigma
    factor prior(x)
    factor copy(x, y)
    factor copy(y, z)
    factor copy(z, x)
"""

_WEIGHTS = "{one = 1.0, pa = 0.3, pb = 0.2, stop = 0.5, same = same, diff = diff}"


def _words(graph: str, variable: str, words: tuple[str, ...]) -> str:
    """A `std.data` list literal of observations of one variable."""
    text = "D.Nil"
    for word in reversed(words):
        text = f'D.Cons({graph}.{variable}.word("{word}"), {text})'
    return text


_TWO = ("aa", "ab", "ba", "bb")
_LOOP = ("a", "ab", "ba", "bb")


def _limits(extra: str = "") -> str:
    return "{states = 4096, work = work, closure = 8" + extra + "}"


def _belief_limits() -> str:
    return _limits(
        ", beam = beam, entries = entries, iterations = iterations, "
        "tolerance = tolerance"
    )


_ENTRIES = f"""
export define top(k : Int, t : String, same : Real, diff : Real, work : Int) : D.List[recording.message.Ranked] !{{}} =
    recording.message.best(k, {{first = recording.first.word(t)}}, {_WEIGHTS}, {_limits()})

export define conditional(m : String, t : String, same : Real, diff : Real, work : Int) : LogWeight !{{}} =
    recording.message.log_prob({{message = recording.message.word(m), first = recording.first.word(t)}}, {_WEIGHTS}, {_limits()})

export define logged_top(k : Int, t : String, lone : LogWeight, lpa : LogWeight, lpb : LogWeight, lstop : LogWeight, lsame : LogWeight, ldiff : LogWeight, work : Int) : D.List[logged.message.Ranked] !{{}} =
    logged.message.best(k, {{first = logged.first.word(t)}}, {{lone = lone, lpa = lpa, lpb = lpb, lstop = lstop, lsame = lsame, ldiff = ldiff}}, {_limits()})

export define dropped_top(t : String, same : Real, diff : Real, work : Int) : D.List[dropped.message.Ranked] !{{}} =
    dropped.message.best(2, {{heard = dropped.heard.word(t)}}, {_WEIGHTS}, {_limits()})

export define dropped_best(k : Int, t : String, same : Real, diff : Real, work : Int) : D.List[dropped.message.Ranked] !{{}} =
    dropped.message.best(k, {{heard = dropped.heard.word(t)}}, {_WEIGHTS}, {_limits()})

export define dropped_beliefs(t : String, same : Real, diff : Real, work : Int, beam : Int, entries : Int, iterations : Int, tolerance : Real) : D.List[dropped.message.Ranked] !{{}} =
    dropped.message.beliefs({{message = {_words("dropped", "message", ("a", "ab", "ba", "abb"))}}}, {{heard = dropped.heard.word(t)}}, {_WEIGHTS}, {_belief_limits()})

export define tree_beliefs(t : String, same : Real, diff : Real, work : Int, beam : Int, entries : Int, iterations : Int, tolerance : Real) : D.List[recording.message.Ranked] !{{}} =
    recording.message.beliefs({{message = {_words("recording", "message", _TWO)}, second = {_words("recording", "second", _TWO)}}}, {{first = recording.first.word(t)}}, {_WEIGHTS}, {_belief_limits()})

export define unlisted(t : String, same : Real, diff : Real, work : Int, beam : Int, entries : Int, iterations : Int, tolerance : Real) : D.List[recording.message.Ranked] !{{}} =
    recording.message.beliefs({{message = {_words("recording", "message", _TWO)}}}, {{first = recording.first.word(t)}}, {_WEIGHTS}, {_belief_limits()})

export define excluded(t : String, same : Real, diff : Real, work : Int, beam : Int, entries : Int, iterations : Int, tolerance : Real) : D.List[recording.message.Ranked] !{{}} =
    recording.message.beliefs({{message = {_words("recording", "message", _TWO)}, first = {_words("recording", "first", ("aa",))}, second = {_words("recording", "second", _TWO)}}}, {{first = recording.first.word(t)}}, {_WEIGHTS}, {_belief_limits()})

export define loop_x(same : Real, diff : Real, work : Int, beam : Int, entries : Int, iterations : Int, tolerance : Real) : D.List[loop.x.Ranked] !{{}} =
    loop.x.beliefs({{x = {_words("loop", "x", _LOOP)}, y = {_words("loop", "y", _LOOP)}}}, {{z = loop.z.word("ab")}}, {_WEIGHTS}, {_belief_limits()})

export define loop_y(same : Real, diff : Real, work : Int, beam : Int, entries : Int, iterations : Int, tolerance : Real) : D.List[loop.y.Ranked] !{{}} =
    loop.y.beliefs({{x = {_words("loop", "x", _LOOP)}, y = {_words("loop", "y", _LOOP)}}}, {{z = loop.z.word("ab")}}, {_WEIGHTS}, {_belief_limits()})

export define loop_spell(w : String) : String !{{}} =
    loop.x.text(loop.x.word(w))
"""

_SOURCE = _DECLARATIONS + _ENTRIES


@cache
def _module() -> QiecModule:
    module = loads(_SOURCE).qiec
    assert module is not None
    return module


def _real(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64)


def _ranked(value: object) -> list[tuple[str, float]]:
    """Read a ranked list as its words and log probabilities."""
    items: list[tuple[str, float]] = []
    while True:
        assert isinstance(value, RuntimeConstructor)
        if not value.fields:
            return items
        head, value = value.fields
        assert isinstance(head, RuntimeRecord)
        word = head.field("word")
        log_prob = head.field("log_prob")
        assert isinstance(word, RuntimeConstructor) and isinstance(
            log_prob, torch.Tensor
        )
        (text,) = word.fields
        assert isinstance(text, str)
        items.append((text.replace(" ", ""), float(log_prob)))


def _prior(word: str) -> float:
    value = _PRIOR["one"] * _PRIOR["stop"]
    for symbol in word:
        value *= _PRIOR["pa"] if symbol == "a" else _PRIOR["pb"]
    return value


def _copy(source: str, target: str, same: float, diff: float) -> float:
    if len(source) != len(target):
        return 0.0
    value = 1.0
    for x, y in zip(source, target, strict=True):
        value *= same if x == y else diff
    return value


def _posterior(first: str, same: float, diff: float) -> dict[str, float]:
    """The law of the message given the first transcription, by enumeration."""
    words = ["".join(item) for item in product(_SIGMA, repeat=len(first))]
    mass = {
        m: _prior(m)
        * _copy(m, first, same, diff)
        * sum(_copy(m, s, same, diff) for s in words)
        for m in words
    }
    total = sum(mass.values())
    return {m: value / total for m, value in mass.items() if value > 0}


def _top(module: QiecModule, k: int, first: str, same: float, diff: float, work: int):
    arguments: tuple[HostValue, ...] = (k, first, _real(same), _real(diff), work)
    return _ranked(invoke_entry(module, "top", arguments).value)


@pytest.mark.parametrize("first", ["ab", "aab", "b"])
@pytest.mark.parametrize("k", [0, 1, 3, 20])
def test_best_ranks_the_posterior_of_a_variable(first, k):
    module = _module()
    law = _posterior(first, 0.8, 0.1)
    ranked = _top(module, k, first, 0.8, 0.1, 100000)
    assert len(ranked) == min(k, len(law))
    assert len({word for word, _ in ranked}) == len(ranked)
    for word, value in ranked:
        assert value == pytest.approx(log(law[word]), rel=1e-12)
    values = [value for _, value in ranked]
    assert values == sorted(values, reverse=True)
    # ties may come in either order, but the top probabilities are the law's
    expected = sorted(law.values(), reverse=True)[: len(ranked)]
    assert [exp(value) for value in values] == pytest.approx(expected, rel=1e-12)


def test_a_ranked_word_has_the_log_probability_of_log_prob():
    module = _module()
    for word, value in _top(module, 4, "ab", 0.8, 0.1, 100000):
        arguments: tuple[HostValue, ...] = (word, "ab", _real(0.8), _real(0.1), 100000)
        given = invoke_entry(module, "conditional", arguments).value
        assert isinstance(given, torch.Tensor)
        assert float(given) == pytest.approx(value, rel=1e-12)


def test_best_ranks_in_the_log_algebra():
    module = _module()
    law = _posterior("ab", 0.8, 0.1)
    # the logged graph has no second transcription, whose sum is constant
    weights = [log(value) for value in (1.0, 0.3, 0.2, 0.5, 0.8, 0.1)]
    arguments: tuple[HostValue, ...] = (3, "ab", *map(_real, weights), 100000)
    ranked = _ranked(invoke_entry(module, "logged_top", arguments).value)
    expected = sorted(law.items(), key=lambda item: -item[1])[:3]
    assert [word for word, _ in ranked] == [word for word, _ in expected]
    assert [value for _, value in ranked] == pytest.approx(
        [log(value) for _, value in expected], rel=1e-12
    )


def _logged_top(k: int, first: str, work: int) -> list[tuple[str, float]]:
    weights = [log(value) for value in (1.0, 0.3, 0.2, 0.5, 0.5, 0.49)]
    arguments: tuple[HostValue, ...] = (k, first, *map(_real, weights), work)
    return _ranked(invoke_entry(_module(), "logged_top", arguments).value)


def test_a_ranking_that_is_not_certain_within_work_is_refused():
    first = "aaaaaaaa"
    # the least work that builds the ranking's machine and its normalizers:
    # below it a construction limit is named, and at it the ranking itself
    # runs out of paths. Which machines the normalizers build depends on
    # the backend, so the search runs the ranking, not an empty one.
    work = 1
    while True:
        with pytest.raises(ExecutionFailure) as error:
            _logged_top(256, first, work)
        if "not certain within limit 'work'" in str(error.value):
            break
        assert "raise `work`" in str(error.value)
        work *= 2
    assert _logged_top(0, first, work) == []
    # near-uniform channels spread the law over 256 words, one path each, so
    # the full ranking needs 256 paths
    assert work < 256
    assert len(_logged_top(256, first, 512)) == 256


def _embeddings(message: str, heard: str) -> int:
    """The ways `heard` is a subsequence of `message`."""
    ways = [1] + [0] * len(heard)
    for symbol in message:
        for position in range(len(heard), 0, -1):
            if heard[position - 1] == symbol:
                ways[position] += ways[position - 1]
    return ways[len(heard)]


def _dropped_law(heard: str, same: float, diff: float, longest: int):
    """The posterior of the dropped graph's message given what was heard.

    A message weighs its prior times the channel's weight of every way it
    deletes down to `heard`: `same` per kept symbol and `diff` per deleted
    one. Messages longer than `longest` are left out; each symbol past the
    heard ones multiplies a message's weight by at most ``0.5 * diff``
    times the length's binomial growth, so their mass is below the
    tolerance the test reads at.
    """
    weights = {}
    for length in range(len(heard), longest + 1):
        for letters in product(_SIGMA, repeat=length):
            message = "".join(letters)
            ways = _embeddings(message, heard)
            if ways:
                prior = _PRIOR["stop"]
                for symbol in message:
                    prior *= _PRIOR["pa"] if symbol == "a" else _PRIOR["pb"]
                weights[message] = (
                    prior * ways * same ** len(heard) * diff ** (length - len(heard))
                )
    total = sum(weights.values())
    return {message: weight / total for message, weight in weights.items()}


def test_a_ranking_through_a_cycle_sums_each_word_over_its_paths():
    # the channel deletes, so the machine of the message given what was
    # heard is cyclic: the ranking enumerates its paths in decreasing
    # weight and scores each word by the total weight of all its paths,
    # certified against the mass of the paths not yet enumerated
    module = _module()
    arguments: tuple[HostValue, ...] = ("ab", _real(0.8), _real(0.1), 100000)
    ranked = _ranked(invoke_entry(module, "dropped_top", arguments).value)
    law = _dropped_law("ab", 0.8, 0.1, 14)
    expected = sorted(law.items(), key=lambda item: -item[1])[:2]
    assert [word for word, _ in ranked] == [word for word, _ in expected]
    assert [value for _, value in ranked] == pytest.approx(
        [log(value) for _, value in expected], rel=1e-9
    )
    # "aab" has two paths, one deleting each "a"; its score is their sum
    assert _embeddings("aab", "ab") == 2


@pytest.mark.parametrize(
    "backend",
    [
        "numpy",
        pytest.param(
            "arcweight",
            marks=pytest.mark.skipif(
                arcweight_module() is None,
                reason="the optional arcweight package is not installed",
            ),
        ),
    ],
)
def test_observed_recipe_ranking_preserves_repeated_paths(monkeypatch, backend):
    adapter = next(
        handler.foreign
        for handler in _module().handlers
        if isinstance(handler.foreign, StringGraphQuery)
        and handler.foreign.operation == "rank"
        and handler.foreign.variables == ("message", "heard")
    )
    graph = _GraphQuery(adapter, f"observed ranking test ({backend})")
    (query,) = graph.components
    values = {
        "one": 1.0,
        "pa": 0.25,
        "pb": 0.125,
        "stop": 0.5,
        "same": 0.5,
        "diff": 0.125,
    }
    reading = (
        *(
            graph.word(variable, (None, (0, 1))[variable])
            for variable in graph.tapes[0]
        ),
        RuntimeRecord(
            labels=query.public_fields,
            values=tuple(_real(values[field]) for field in query.public_fields),
        ),
        tuple(torch.tensor(limit) for limit in (8, 64, 1000)),
    )
    # This takes all paths through one deletion, including the two ways
    # to delete an "a" from "aab" or a "b" from "abb".
    count = 7
    with engine_options(enabled=False):
        legacy = query.ranked_paths(reading, count)
    assert len(legacy) == count
    assert len({words for words, _ in legacy}) == 5

    attempts = 0

    def over_budget(states, work):
        nonlocal attempts
        attempts += 1
        raise ValueError("unobserved construction failed") from RelationLimitError(
            "composition exceeds max_states"
        )

    monkeypatch.setattr(query, "machine", over_budget)
    with engine_options(backend=backend):
        recovered = query.ranked_paths(reading, count)
        assert query.ranked_paths(reading, 1)[0] == recovered[0]
    assert attempts == 1
    assert [float(weight) for _, weight in recovered] == pytest.approx(
        [float(weight) for _, weight in legacy], abs=1e-13, rel=0
    )
    assert sorted(
        (words, round(float(weight), 12)) for words, weight in recovered
    ) == sorted((words, round(float(weight), 12)) for words, weight in legacy)


def _arcweight_dropped(aw, heard: str, same: float, diff: float):
    """The dropped graph given what was heard, built in ArcWeight's log semiring.

    The prior is an acceptor of the message and the channel a transducer
    from the message to what is heard, deleting a symbol at `diff` and
    keeping it at `same`, as `_DECLARATIONS` declares them; composed with an
    acceptor of `heard`, the machine's input strings are the messages, each
    weighing the sum over its paths, the deletions that leave `heard`.
    """
    symbol = {letter: index + 1 for index, letter in enumerate(_SIGMA)}
    prior = aw.Fst("log")
    prior.add_states(1)
    prior.start = 0
    prior.set_final(0, -log(_PRIOR["stop"]))
    for letter, name in (("a", "pa"), ("b", "pb")):
        prior.add_arc(0, symbol[letter], symbol[letter], -log(_PRIOR[name]), 0)
    channel = aw.Fst("log")
    channel.add_states(1)
    channel.start = 0
    channel.set_final(0, 0.0)
    for letter in _SIGMA:
        channel.add_arc(0, symbol[letter], symbol[letter], -log(same), 0)
        channel.add_arc(0, symbol[letter], 0, -log(diff), 0)
    observed = aw.Fst("log")
    observed.add_states(len(heard) + 1)
    observed.start = 0
    observed.set_final(len(heard), 0.0)
    for position, letter in enumerate(heard):
        observed.add_arc(position, symbol[letter], symbol[letter], 0.0, position + 1)
    machine = aw.compose(aw.compose(prior, channel), observed)
    return machine, {index: letter for letter, index in symbol.items()}


@pytest.mark.skipif(
    arcweight_module() is None, reason="the optional arcweight package is not installed"
)
def test_best_words_are_arcweights_n_best_strings_by_mass():
    aw = arcweight_module()
    assert aw is not None
    machine, letters = _arcweight_dropped(aw, "ab", 0.8, 0.1)
    # the total weight of every message: the distance from the start to the
    # final states, read backward
    total = float(aw.shortest_distance(machine, reverse=True)[machine.start])
    k = 6
    strings = aw.n_best_strings(machine, k, tape="input")
    expected = [
        ("".join(letters[label] for label in labels), total - cost)
        for labels, cost in strings
    ]
    module = _module()
    arguments: tuple[HostValue, ...] = (k, "ab", _real(0.8), _real(0.1), 100000)
    ranked = _ranked(invoke_entry(module, "dropped_best", arguments).value)
    assert len(ranked) == len(expected) == k
    for (word, value), (theirs, logp) in zip(ranked, expected, strict=True):
        assert value == pytest.approx(logp, rel=1e-9, abs=1e-12)
    # words tied in probability may come in either order, but every word
    # above the k-th probability is in both rankings
    last = ranked[-1][1]
    assert {w for w, v in ranked if v > last + 1e-9} == {
        w for w, v in expected if v > last + 1e-9
    }


def _settings(
    beam: int = 8, entries: int = 10000, iterations: int = 200, tolerance: float = 1e-12
) -> tuple[HostValue, ...]:
    return (_real(0.8), _real(0.1), 100000, beam, entries, iterations, _real(tolerance))


def test_beliefs_on_a_forest_are_the_conditional_within_the_candidates():
    module = _module()
    law = _posterior("ab", 0.8, 0.1)
    beliefs = _ranked(invoke_entry(module, "tree_beliefs", ("ab", *_settings())).value)
    assert [word for word, _ in beliefs] == list(_TWO)
    for word, value in beliefs:
        assert value == pytest.approx(log(law[word]), rel=1e-9)


def test_beliefs_serve_a_cyclic_machine_that_ranking_refuses():
    module = _module()
    beliefs = _ranked(
        invoke_entry(
            module,
            "dropped_beliefs",
            ("ab", _real(0.8), _real(0.1), 100000, 8, 10000, 200, _real(1e-12)),
        ).value
    )
    # the message spells the heard word with deletions of weight diff each
    mass = {
        "a": 0.0,
        "ab": _prior("ab") * 0.8 * 0.8,
        "ba": 0.0,
        # either b of abb may be the one deleted
        "abb": _prior("abb") * 2 * 0.8 * 0.8 * 0.1,
    }
    total = sum(mass.values())
    for word, value in beliefs:
        if mass[word] == 0:
            assert value == float("-inf")
        else:
            assert value == pytest.approx(log(mass[word] / total), rel=1e-9)


def _python_beliefs(beam: int) -> PrunedStringBeliefResult:
    """The Python runtime's beliefs on the same loop and candidates."""
    syntax = parse(_SOURCE)
    spec = authored_string_graph_specs(
        syntax, authored_relation_specs(syntax, "loop_reference", "<loop>"), "<loop>"
    )["loop"]
    values = {"one": 1.0, "pa": 0.3, "pb": 0.2, "stop": 0.5, "same": 0.8, "diff": 0.1}
    bindings: dict[ParameterId, torch.Tensor] = {}
    for _, relation in spec.relations:
        assert isinstance(relation, RationalRelationSpec)
        for name, identity, constant in zip(
            relation.weight_names,
            relation.weight_parameters,
            relation.slot_constants,
            strict=True,
        ):
            if constant is None:
                bindings.setdefault(identity, _real(values[name]))
    codes = {"a": (0,), "ab": (0, 1), "ba": (1, 0), "bb": (1, 1)}
    candidates = tuple(codes[word] for word in _LOOP)
    config = PrunedStringBPConfig(
        supports=(("x", candidates), ("y", candidates), ("z", ((0, 1),))),
        beam=beam,
        max_sweeps=200,
        max_entries=10000,
        max_states=1_000_000,
        max_work=1_000_000,
        max_closure_size=8,
        tolerance=1e-12,
    )
    return config.infer(spec, bindings)


@pytest.mark.parametrize("beam", [4, 3, 2])
def test_beliefs_on_a_cycle_match_the_python_runtime(beam):
    module = _module()
    expected = _python_beliefs(beam)
    for entry, name in (("loop_x", "x"), ("loop_y", "y")):
        arguments = _settings(beam=beam)
        if expected.status == "empty_support":
            with pytest.raises(ExecutionFailure, match="have no support"):
                invoke_entry(module, entry, arguments)
            continue
        assert expected.status == "converged" and expected.log_marginals is not None
        beliefs = _ranked(invoke_entry(module, entry, arguments).value)
        assert [word for word, _ in beliefs] == list(_LOOP)
        assert [value for _, value in beliefs] == pytest.approx(
            [float(value) for value in expected.log_marginals[name]],
            rel=1e-9,
            abs=1e-12,
        )


def test_the_beams_of_the_cycle_test_include_a_converged_and_an_empty_support():
    assert {_python_beliefs(beam).status for beam in (4, 3, 2)} >= {
        "converged",
        "empty_support",
    }


@pytest.mark.parametrize(
    ("entry", "arguments", "message"),
    [
        (
            "unlisted",
            ("ab", *_settings()),
            "'second' of 'recording' is unobserved and has no candidates",
        ),
        ("excluded", ("ab", *_settings()), "exclude its observation"),
        ("loop_x", _settings(iterations=1, tolerance=1e-15), "did not converge"),
        ("loop_x", _settings(entries=10), "more than limit 'entries' = 10"),
        ("loop_x", _settings(beam=0), "limit 'beam' is out of range"),
    ],
)
def test_beliefs_refuse_what_they_cannot_answer(entry, arguments, message):
    with pytest.raises(ExecutionFailure, match=message):
        invoke_entry(_module(), entry, arguments)


def test_a_cyclic_graph_still_renders_its_words():
    assert invoke_entry(_module(), "loop_spell", ("ab",)).value == "ab"


@pytest.mark.parametrize("target", ["stan", "pyro", "numpyro", "pymc", "turing"])
def test_rankings_and_beliefs_are_refused_by_every_target(target):
    refused = {
        item.computation
        for item in outcome_capability_diagnostics(_module(), target)
        if item.feature == "string-graph-query"
    }
    assert {"top", "logged_top", "tree_beliefs", "loop_x"} <= refused


def test_the_module_round_trips_through_the_wire_format():
    module = _module()
    decoded = wire_loads(dumps(module))
    assert isinstance(decoded, QiecModule)
    for entry, arguments in (
        ("top", (3, "ab", _real(0.8), _real(0.1), 100000)),
        ("loop_x", _settings()),
    ):
        assert _ranked(invoke_entry(decoded, entry, arguments).value) == _ranked(
            invoke_entry(module, entry, arguments).value
        )


_WITHOUT_LISTS = _DECLARATIONS.replace("import std.data as D\n", "")


def test_a_ranking_without_std_data_is_refused_where_it_is_called():
    assert loads(_WITHOUT_LISTS).qiec is not None
    call = (
        "\nexport define first_word() : Real !{} =\n"
        "    recording.message.best(1, {}, {one = 1.0, pa = 0.3, pb = 0.2, "
        "stop = 0.5, same = 0.8, diff = 0.1}, {states = 64, work = 64, closure = 8})\n"
    )
    with pytest.raises(QiecDiagnosticError, match="import std.data to use it"):
        loads(_WITHOUT_LISTS + call)
