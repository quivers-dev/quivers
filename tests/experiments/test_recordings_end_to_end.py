"""A recognizer's transcriptions scored against reference transcriptions, end to end.

Each recording is a record of the recognizer's transcription and a list of
reference transcriptions, each a record of a transcriber and a string; a
transcriber may be missing from a recording, so the lists differ in length.
A program scores every recording with relation queries
(`channel.log_prob(channel.tape0(m), channel.tape1(h), weights, limits)`)
inside a `traverse` over an object whose size the data decide, and an
experiment fits the channel's deletion rate by `svi`.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl import loads
from quivers.qiec.entries import invoke_entry, json_value
from quivers.qiec.module import _children
from quivers.qiec.terms import Traverse

MODULE = """import std.strings as S

family Refs : Type
    constructor NoRefs : Refs
    constructor MoreRefs : Reference * Refs -> Refs

record Reference {transcriber : String, text : String}
record Recording {hyp : String, refs : Refs}

object Sigma : {a, b}
object Row : FinSet _
object Out : Real 1

relation channel [algebra=markov]
    input Sigma
    output Sigma
    state q
    initial q [weight=1.0]
    for x in Sigma
        arc q -> q [labels=(x, x), weight=keep]
        arc q -> q [labels=(x, eps), weight=drop]
    final q [weight=stop]

export define pair(m : String, h : String, p : Real) : Real !{} =
    let lim <- S.limits()
    let l <- channel.log_prob(channel.tape0(m), channel.tape1(h), {keep = 0.9 * (1.0 - p), drop = 0.9 * p, stop = 0.1}, lim)
    return weight_value(l)

define against(refs : Refs, h : String, p : Real) : Real !{} =
    case refs
        NoRefs =>
            return 0.0
        MoreRefs(r, rest) =>
            let here <- pair(r.text, h, p)
            let others <- against(rest, h, p)
            return here + others

define recording(r : Recording, p : Real) : Real !{} =
    let total <- against(r.refs, r.hyp, p)
    return total

export define loglik[n : Nat](rs : Recording[Fin n], p : Real) : Real !{} =
    let scores <- traverse(rs, r -> recording(r, p))
    return fold(scores, 0.0, acc -> s -> acc + s)

export program fit(recordings : Recording[Fin Row]) : Row -> Out
    let p <- sample Beta(concentration1=2.0, concentration0=2.0)
    let scores <- traverse(recordings, r -> recording(r, p))
    let total = fold(scores, 0.0, acc -> s -> acc + s)
    score lik = total
    return p

experiment drop_rate
    program fit
    data recordings <- "recordings.json"
    infer svi(steps = 120)
    seed 5
"""

DELETION = 0.25
"""The rate at which the simulated recognizer drops a symbol."""


def _recordings(count: int, seed: int = 3) -> list[dict[str, object]]:
    rng = random.Random(seed)
    words = ["ab", "ba", "aab", "bba", "abab", "b", "aa", "bab"]
    recordings = []
    for _ in range(count):
        message = rng.choice(words)
        heard = "".join(c for c in message if rng.random() > DELETION) or message[0]
        refs = [
            {"transcriber": who, "text": message}
            for who in ("t1", "t2", "t3")
            if rng.random() < 0.7
        ]
        recordings.append({"hyp": heard, "refs": refs})
    return recordings


def _project(tmp_path: Path, recordings: list[dict[str, object]]) -> Path:
    (tmp_path / ".qvr").mkdir(exist_ok=True)
    (tmp_path / "recordings.json").write_text(json.dumps(recordings))
    module = tmp_path / "asr.qvr"
    module.write_text(MODULE, encoding="utf-8")
    return module


def test_the_data_have_missing_transcribers():
    recordings = _recordings(12)
    lengths = {len(item["refs"]) for item in recordings}  # type: ignore[arg-type]
    assert len(lengths) > 1


def test_the_likelihood_is_the_sum_of_the_relation_queries():
    recordings = _recordings(12)
    module = loads(MODULE, data={"recordings": recordings}).qiec
    p = 0.3
    total = invoke_entry(
        module,
        "loglik",
        (json_value(recordings), json_value(p)),
        static_arguments=(f"n={len(recordings)}",),
    ).value
    expected = 0.0
    for item in recordings:
        for ref in item["refs"]:  # type: ignore[union-attr]
            expected += float(
                invoke_entry(
                    module, "pair", (ref["text"], item["hyp"], json_value(p))
                ).value
            )
    assert float(total) == pytest.approx(expected, rel=1e-12)


def test_the_number_of_recordings_comes_from_the_data():
    sizes = []
    for count in (5, 40):
        data = {"recordings": _recordings(count)}
        module = loads(MODULE, data=data).qiec
        fit = next(item for item in module.computations if item.name == "fit")
        pending, loops = [fit.body], 0
        while pending:
            node = pending.pop()
            loops += isinstance(node, Traverse)
            pending.extend(_children(node))
        assert loops == 1
        sizes.append(len(str(fit.body)))
    # the specialized program differs only in the digits of its extent
    assert abs(sizes[1] - sizes[0]) < 50


def test_an_experiment_fits_the_deletion_rate(tmp_path, capsys):
    module = _project(tmp_path, _recordings(12))
    assert main(["experiment", "run", f"{module}:drop_rate"]) == 0
    found = re.search(r"p: mean ([0-9.]+)", capsys.readouterr().out)
    assert found is not None
    assert 0.15 < float(found.group(1)) < 0.4
